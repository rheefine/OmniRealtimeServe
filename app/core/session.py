"""Session Context - manages state and async loops for a WebSocket session.

Each session has:
- recv_loop: Receives client messages -> input_queue
- vad_loop: Processes audio with VAD -> commit_queue
- inference_loop: Runs encode/LLM/decode -> output_queue
- send_loop: Sends events to client
"""
import asyncio
import base64
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional
from uuid import uuid4

import numpy as np

from ..config import (
    INPUT_QUEUE_MAX_SIZE,
    COMMIT_QUEUE_MAX_SIZE,
    OUTPUT_QUEUE_MAX_SIZE,
    INPUT_SAMPLE_RATE,
    OUTPUT_CHUNK_MS,
    settings,
)
from ..schemas.events import (
    SessionConfig,
    SessionCreatedEvent,
    SessionCreatedPayload,
    SessionUpdatedEvent,
    SessionUpdatedPayload,
    SpeechStartedEvent,
    SpeechStartedPayload,
    SpeechStoppedEvent,
    SpeechStoppedPayload,
    InputAudioCommittedEvent,
    InputAudioCommittedPayload,
    ConversationItemCreatedEvent,
    ConversationItemCreatedPayload,
    ResponseCreatedEvent,
    ResponseCreatedPayload,
    OutputAudioDeltaEvent,
    OutputAudioDeltaPayload,
    OutputAudioDoneEvent,
    OutputAudioDonePayload,
    ResponseDoneEvent,
    ResponseDonePayload,
    ErrorEvent,
    ErrorPayload,
    parse_client_event,
)
from ..schemas.session import SessionConfig as SessionConfigModel
from ..schemas.audio import InputAudioFormat, OutputAudioFormat, TurnDetectionConfig
from .vad import VADProcessor
from .conversation import ConversationState, ConversationItem

logger = logging.getLogger(__name__)


@dataclass
class SessionMetrics:
    """Session-level metrics for logging."""
    turn_count: int = 0
    inference_start_ms: int = 0
    inference_end_ms: int = 0
    first_delta_ms: int = 0
    total_audio_sent_ms: int = 0


@dataclass
class SessionContext:
    """
    Context for a single WebSocket session.

    Manages all async loops and state for real-time S2S processing.
    """
    session_id: str = field(default_factory=lambda: str(uuid4()))
    config: SessionConfigModel = field(default_factory=SessionConfigModel)

    # Queues
    input_queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=INPUT_QUEUE_MAX_SIZE))
    commit_queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=COMMIT_QUEUE_MAX_SIZE))
    output_queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=OUTPUT_QUEUE_MAX_SIZE))

    # State
    vad: VADProcessor = field(default_factory=VADProcessor)
    conversation: ConversationState = field(default_factory=ConversationState)
    metrics: SessionMetrics = field(default_factory=SessionMetrics)

    # Response tracking
    current_response_id: Optional[str] = None
    current_item_id: Optional[str] = None
    is_generating: bool = False
    cancel_requested: bool = False

    # Task references
    tasks: list = field(default_factory=list)
    is_active: bool = True

    def update_config(self, updates: dict) -> None:
        """Update session configuration."""
        if "input_audio_format" in updates and updates["input_audio_format"]:
            self.config.input_audio_format = InputAudioFormat(**updates["input_audio_format"])
        if "output_audio_format" in updates and updates["output_audio_format"]:
            self.config.output_audio_format = OutputAudioFormat(**updates["output_audio_format"])
        if "turn_detection" in updates and updates["turn_detection"]:
            self.config.turn_detection = TurnDetectionConfig(**updates["turn_detection"])
            # Update VAD parameters
            self.vad.speech_threshold_dbfs = self.config.turn_detection.speech_threshold_dbfs
            self.vad.hysteresis_db = self.config.turn_detection.hysteresis_db
            self.vad.__post_init__()  # Recalculate thresholds
        if "instructions" in updates and updates["instructions"] is not None:
            self.config.instructions = updates["instructions"]
        if "voice" in updates and updates["voice"] is not None:
            self.config.voice = updates["voice"]
        if "metadata" in updates and updates["metadata"] is not None:
            self.config.metadata = updates["metadata"]

    async def send_event(self, event: Any) -> None:
        """Queue an event for sending to client."""
        if not self.is_active:
            return
        event.session_id = self.session_id
        try:
            await self.output_queue.put(event)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"[{self.session_id}] Failed to enqueue event {event.type}: {e}")

    async def send_error(self, code: str, message: str, details: dict = None) -> None:
        """Send an error event."""
        await self.send_event(ErrorEvent(
            payload=ErrorPayload(code=code, message=message, details=details)
        ))

    def cancel_response(self) -> bool:
        """Request cancellation of current response."""
        if self.is_generating:
            self.cancel_requested = True
            return True
        return False

    async def cleanup(self) -> None:
        """Clean up session resources."""
        self.is_active = False

        # Cancel all tasks
        for task in self.tasks:
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        # Clear queues
        while not self.input_queue.empty():
            try:
                self.input_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

        while not self.commit_queue.empty():
            try:
                self.commit_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

        while not self.output_queue.empty():
            try:
                self.output_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

        logger.info(f"[{self.session_id}] Session cleaned up")


async def vad_loop(session: SessionContext) -> None:
    """
    VAD processing loop.

    Reads from input_queue, processes through VAD, emits events,
    and sends committed utterances to commit_queue.
    """
    logger.info(f"[{session.session_id}] VAD loop started")

    try:
        while session.is_active:
            try:
                # Get audio chunk from input queue
                audio_chunk = await asyncio.wait_for(
                    session.input_queue.get(),
                    timeout=0.1
                )
            except asyncio.TimeoutError:
                continue

            if audio_chunk is None:
                break

            # Process through VAD
            events = session.vad.process_audio(audio_chunk)

            for event in events:
                if event.type == "speech_started":
                    await session.send_event(SpeechStartedEvent(
                        payload=SpeechStartedPayload(audio_start_ms=event.audio_ms)
                    ))
                    logger.debug(f"[{session.session_id}] Speech started at {event.audio_ms}ms")

                elif event.type == "speech_stopped":
                    await session.send_event(SpeechStoppedEvent(
                        payload=SpeechStoppedPayload(audio_end_ms=event.audio_ms)
                    ))
                    logger.debug(f"[{session.session_id}] Speech stopped at {event.audio_ms}ms")

                elif event.type == "committed":
                    if event.audio_data is not None and len(event.audio_data) > 0:
                        # Create conversation item
                        item = session.conversation.add_user_item(
                            audio_data=event.audio_data,
                            audio_start_ms=0,  # Relative to utterance
                            audio_end_ms=len(event.audio_data) * 1000 // INPUT_SAMPLE_RATE
                        )

                        # Send committed event
                        await session.send_event(InputAudioCommittedEvent(
                            payload=InputAudioCommittedPayload(
                                item_id=item.item_id,
                                audio_start_ms=0,
                                audio_end_ms=item.audio_end_ms
                            )
                        ))

                        # Send item created event
                        await session.send_event(ConversationItemCreatedEvent(
                            payload=ConversationItemCreatedPayload(
                                item_id=item.item_id,
                                role="user",
                                content_type="audio"
                            )
                        ))

                        # Queue for inference
                        try:
                            session.commit_queue.put_nowait((item, event.audio_data))
                            session.metrics.turn_count += 1
                            logger.info(f"[{session.session_id}] Committed utterance {item.item_id}, "
                                        f"duration: {item.audio_end_ms}ms")
                        except asyncio.QueueFull:
                            logger.warning(f"[{session.session_id}] Commit queue full, dropping utterance")

    except asyncio.CancelledError:
        logger.debug(f"[{session.session_id}] VAD loop cancelled")
    except Exception as e:
        logger.error(f"[{session.session_id}] VAD loop error: {e}")
        await session.send_error("vad_error", str(e))

    logger.info(f"[{session.session_id}] VAD loop ended")


async def inference_loop(session: SessionContext, pipeline) -> None:
    """
    Inference processing loop.

    Reads committed utterances from commit_queue, runs through pipeline,
    and sends audio deltas to output_queue.
    """
    logger.info(f"[{session.session_id}] Inference loop started")

    try:
        while session.is_active:
            try:
                # Get committed utterance
                item_data = await asyncio.wait_for(
                    session.commit_queue.get(),
                    timeout=0.1
                )
            except asyncio.TimeoutError:
                continue

            if item_data is None:
                break

            item, audio_data = item_data

            # Start response
            response_id = str(uuid4())
            response_item_id = str(uuid4())
            session.current_response_id = response_id
            session.current_item_id = response_item_id
            session.is_generating = True
            session.cancel_requested = False

            session.metrics.inference_start_ms = int(time.time() * 1000)

            # Send response created
            await session.send_event(ResponseCreatedEvent(
                payload=ResponseCreatedPayload(
                    response_id=response_id,
                    item_id=response_item_id
                )
            ))

            # Send item created for assistant
            await session.send_event(ConversationItemCreatedEvent(
                payload=ConversationItemCreatedPayload(
                    item_id=response_item_id,
                    role="assistant",
                    content_type="audio"
                )
            ))

            # Start conversation response tracking
            session.conversation.start_response(response_id)

            logger.info(f"[{session.session_id}] Starting inference for response {response_id}")

            first_delta = True
            total_audio_ms = 0
            cancelled = False

            try:
                # Run pipeline
                async for event_type, audio_chunk, offset_ms in pipeline.generate_response(
                    pcm16_audio=audio_data,
                    instructions=session.config.instructions,
                    voice=session.config.voice or settings.default_voice,
                ):
                    # Check for cancellation
                    if session.cancel_requested:
                        cancelled = True
                        break

                    if event_type == "delta" and audio_chunk:
                        if first_delta:
                            session.metrics.first_delta_ms = int(time.time() * 1000)
                            first_delta = False
                            logger.info(f"[{session.session_id}] First delta at "
                                         f"{session.metrics.first_delta_ms - session.metrics.inference_start_ms}ms")

                        # Encode audio as base64
                        audio_b64 = base64.b64encode(audio_chunk).decode("ascii")

                        await session.send_event(OutputAudioDeltaEvent(
                            payload=OutputAudioDeltaPayload(
                                response_id=response_id,
                                item_id=response_item_id,
                                audio=audio_b64,
                                chunk_ms=OUTPUT_CHUNK_MS,
                                audio_offset_ms=offset_ms
                            )
                        ))
                        total_audio_ms = offset_ms + OUTPUT_CHUNK_MS

                    elif event_type == "done":
                        total_audio_ms = offset_ms

            except Exception as e:
                logger.error(f"[{session.session_id}] Inference error: {e}")
                await session.send_error("inference_error", str(e))
                cancelled = True

            # Send completion events
            session.metrics.inference_end_ms = int(time.time() * 1000)
            session.metrics.total_audio_sent_ms += total_audio_ms

            await session.send_event(OutputAudioDoneEvent(
                payload=OutputAudioDonePayload(
                    response_id=response_id,
                    item_id=response_item_id,
                    total_duration_ms=total_audio_ms
                )
            ))

            await session.send_event(ResponseDoneEvent(
                payload=ResponseDonePayload(
                    response_id=response_id,
                    item_id=response_item_id,
                    status="cancelled" if cancelled else "completed"
                )
            ))

            # Finish conversation response
            session.conversation.finish_response(duration_ms=total_audio_ms)

            session.is_generating = False
            session.current_response_id = None
            session.current_item_id = None

            total_latency_ms = session.metrics.inference_end_ms - session.metrics.inference_start_ms
            ttfa_ms = None
            if session.metrics.first_delta_ms and session.metrics.inference_start_ms:
                ttfa_ms = session.metrics.first_delta_ms - session.metrics.inference_start_ms

            logger.info(f"[{session.session_id}] Response {response_id} completed, "
                        f"duration: {total_audio_ms}ms, "
                        f"ttfa_ms: {ttfa_ms if ttfa_ms is not None else 'n/a'}, "
                        f"total_latency_ms: {total_latency_ms}ms")

    except asyncio.CancelledError:
        logger.debug(f"[{session.session_id}] Inference loop cancelled")
    except Exception as e:
        logger.error(f"[{session.session_id}] Inference loop error: {e}")

    logger.info(f"[{session.session_id}] Inference loop ended")
