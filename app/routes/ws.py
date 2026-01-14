"""WebSocket routes for the Realtime S2S server."""
import asyncio
import base64
import json
import logging

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..config import settings
from ..core.session import SessionContext, vad_loop, inference_loop
from ..schemas.events import (
    ConversationItemTruncateEvent,
    InputAudioBufferAppendEvent,
    ResponseCancelEvent,
    SessionCreatedEvent,
    SessionCreatedPayload,
    SessionUpdateEvent,
    SessionUpdatedEvent,
    SessionUpdatedPayload,
    parse_client_event,
)

logger = logging.getLogger(__name__)
router = APIRouter()


async def recv_loop(websocket: WebSocket, session: SessionContext) -> None:
    """
    Receive loop - handles incoming WebSocket messages.

    Parses JSON events and routes them appropriately:
    - session.update -> update session config
    - input_audio_buffer.append -> queue audio for VAD
    - response.cancel -> cancel current response
    - conversation.item.truncate -> truncate item
    """
    logger.info(f"[{session.session_id}] Recv loop started")

    try:
        while session.is_active:
            try:
                # Receive message
                data = await websocket.receive()

                if data["type"] == "websocket.disconnect":
                    break

                if "text" in data:
                    # JSON message
                    try:
                        msg = json.loads(data["text"])
                        event = parse_client_event(msg)
                    except (json.JSONDecodeError, ValueError) as e:
                        await session.send_error("invalid_event", str(e))
                        continue

                    await handle_client_event(event, session)

                elif "bytes" in data:
                    # Binary audio (optional fast path)
                    audio_bytes = data["bytes"]
                    audio_np = np.frombuffer(audio_bytes, dtype=np.int16)
                    try:
                        session.input_queue.put_nowait(audio_np)
                    except asyncio.QueueFull:
                        logger.warning(f"[{session.session_id}] Input queue full, dropping audio")

            except WebSocketDisconnect:
                break

    except asyncio.CancelledError:
        logger.debug(f"[{session.session_id}] Recv loop cancelled")
    except Exception as e:
        logger.error(f"[{session.session_id}] Recv loop error: {e}")

    logger.info(f"[{session.session_id}] Recv loop ended")


async def handle_client_event(event, session: SessionContext) -> None:
    """Handle a parsed client event."""
    if isinstance(event, SessionUpdateEvent):
        # Update session config
        session.update_config(event.payload.model_dump(exclude_none=True))
        await session.send_event(SessionUpdatedEvent(
            payload=SessionUpdatedPayload(config=session.config)
        ))
        logger.info(f"[{session.session_id}] Session updated")

    elif isinstance(event, InputAudioBufferAppendEvent):
        # Decode and queue audio
        try:
            audio_bytes = base64.b64decode(event.payload.audio)
            audio_np = np.frombuffer(audio_bytes, dtype=np.int16)
            session.input_queue.put_nowait(audio_np)
        except Exception as e:
            await session.send_error("audio_decode_error", str(e))

    elif isinstance(event, ResponseCancelEvent):
        # Cancel current response
        if session.cancel_response():
            logger.info(f"[{session.session_id}] Response cancelled")
        else:
            logger.debug(f"[{session.session_id}] No response to cancel")

    elif isinstance(event, ConversationItemTruncateEvent):
        # Truncate conversation item
        item_id = event.payload.item_id
        offset_ms = event.payload.offset_ms
        if session.conversation.truncate_item(item_id, offset_ms):
            logger.info(f"[{session.session_id}] Truncated item {item_id} at {offset_ms}ms")
        else:
            await session.send_error("item_not_found", f"Item {item_id} not found")


async def send_loop(websocket: WebSocket, session: SessionContext) -> None:
    """
    Send loop - sends events from output queue to WebSocket.
    """
    logger.info(f"[{session.session_id}] Send loop started")

    try:
        while session.is_active:
            try:
                event = await asyncio.wait_for(
                    session.output_queue.get(),
                    timeout=0.1
                )
            except asyncio.TimeoutError:
                continue

            if event is None:
                break

            # Serialize and send
            try:
                event_json = event.model_dump_json()
                await websocket.send_text(event_json)
            except Exception as e:
                logger.error(f"[{session.session_id}] Send error: {e}")
                break

    except asyncio.CancelledError:
        logger.debug(f"[{session.session_id}] Send loop cancelled")
    except Exception as e:
        logger.error(f"[{session.session_id}] Send loop error: {e}")

    logger.info(f"[{session.session_id}] Send loop ended")


@router.websocket(settings.ws_path)
async def websocket_endpoint(websocket: WebSocket):
    """
    Main WebSocket endpoint for real-time S2S.

    Protocol:
    1. Client connects
    2. Server sends session.created
    3. Client sends session.update (optional)
    4. Client streams audio via input_audio_buffer.append
    5. Server sends VAD events and audio responses
    6. Client can send response.cancel for barge-in
    """
    await websocket.accept()

    pipeline = getattr(websocket.app.state, "pipeline", None)
    if pipeline is None:
        await websocket.send_json({
            "type": "error",
            "payload": {
                "code": "pipeline_not_loaded",
                "message": "Model pipeline not loaded"
            }
        })
        await websocket.close()
        return

    # Create session
    session = SessionContext()
    logger.info(f"[{session.session_id}] New WebSocket connection")

    # Send session.created
    await websocket.send_text(SessionCreatedEvent(
        session_id=session.session_id,
        payload=SessionCreatedPayload(
            session_id=session.session_id,
            config=session.config
        )
    ).model_dump_json())

    # Start async loops
    recv_task = asyncio.create_task(recv_loop(websocket, session))
    vad_task = asyncio.create_task(vad_loop(session))
    inference_task = asyncio.create_task(inference_loop(session, pipeline))
    send_task = asyncio.create_task(send_loop(websocket, session))

    session.tasks = [recv_task, vad_task, inference_task, send_task]

    try:
        # Wait for recv loop to end (client disconnect)
        await recv_task
    except Exception as e:
        logger.error(f"[{session.session_id}] WebSocket error: {e}")
    finally:
        # Cleanup
        await session.cleanup()
        try:
            await websocket.close()
        except Exception:
            pass

    logger.info(f"[{session.session_id}] WebSocket connection closed. "
                f"Turns: {session.metrics.turn_count}, "
                f"Total audio: {session.metrics.total_audio_sent_ms}ms")


# Alternative endpoint name for compatibility
@router.websocket("/realtime")
async def realtime_endpoint(websocket: WebSocket):
    """Alias for /ws endpoint."""
    await websocket_endpoint(websocket)
