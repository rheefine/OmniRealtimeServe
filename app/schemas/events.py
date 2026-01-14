"""WebSocket Event DTOs - OpenAI Realtime-compatible protocol."""
from typing import Annotated, Any, Literal, Optional, Union
from uuid import uuid4
from pydantic import BaseModel, Field
import time

from .session import SessionConfig


# =============================================================================
# Common Envelope
# =============================================================================
class EventBase(BaseModel):
    """Base event envelope."""
    type: str
    event_id: str = Field(default_factory=lambda: str(uuid4()))
    session_id: Optional[str] = None
    timestamp_ms: int = Field(default_factory=lambda: int(time.time() * 1000))


# =============================================================================
# Client -> Server Events
# =============================================================================
class SessionUpdatePayload(BaseModel):
    """Payload for session.update."""
    input_audio_format: Optional[dict] = None
    output_audio_format: Optional[dict] = None
    turn_detection: Optional[dict] = None
    instructions: Optional[str] = None
    voice: Optional[str] = None
    metadata: Optional[dict[str, Any]] = None


class SessionUpdateEvent(EventBase):
    """Client event: session.update - configure session after connection."""
    type: Literal["session.update"] = "session.update"
    payload: SessionUpdatePayload


class InputAudioBufferAppendPayload(BaseModel):
    """Payload for input_audio_buffer.append."""
    audio: str = Field(..., description="Base64-encoded PCM16 LE audio")
    chunk_ms: int = Field(default=20, description="Chunk duration in ms")


class InputAudioBufferAppendEvent(EventBase):
    """Client event: input_audio_buffer.append - send audio chunk."""
    type: Literal["input_audio_buffer.append"] = "input_audio_buffer.append"
    payload: InputAudioBufferAppendPayload


class ResponseCancelPayload(BaseModel):
    """Payload for response.cancel."""
    response_id: Optional[str] = None


class ResponseCancelEvent(EventBase):
    """Client event: response.cancel - cancel ongoing response (barge-in)."""
    type: Literal["response.cancel"] = "response.cancel"
    payload: ResponseCancelPayload = Field(default_factory=ResponseCancelPayload)


class ConversationItemTruncatePayload(BaseModel):
    """Payload for conversation.item.truncate."""
    item_id: str = Field(..., description="ID of the item to truncate")
    offset_ms: int = Field(..., description="Client playback position in ms")


class ConversationItemTruncateEvent(EventBase):
    """Client event: conversation.item.truncate - report playback position."""
    type: Literal["conversation.item.truncate"] = "conversation.item.truncate"
    payload: ConversationItemTruncatePayload


# Union of all client events
ClientEvent = Annotated[
    Union[
        SessionUpdateEvent,
        InputAudioBufferAppendEvent,
        ResponseCancelEvent,
        ConversationItemTruncateEvent,
    ],
    Field(discriminator="type"),
]


# =============================================================================
# Server -> Client Events
# =============================================================================
class SessionCreatedPayload(BaseModel):
    """Payload for session.created."""
    session_id: str
    config: SessionConfig


class SessionCreatedEvent(EventBase):
    """Server event: session.created - session initialized."""
    type: Literal["session.created"] = "session.created"
    payload: SessionCreatedPayload


class SessionUpdatedPayload(BaseModel):
    """Payload for session.updated."""
    config: SessionConfig


class SessionUpdatedEvent(EventBase):
    """Server event: session.updated - session config updated."""
    type: Literal["session.updated"] = "session.updated"
    payload: SessionUpdatedPayload


class SpeechStartedPayload(BaseModel):
    """Payload for input_audio_buffer.speech_started."""
    audio_start_ms: int = Field(..., description="Start time of speech in session audio")


class SpeechStartedEvent(EventBase):
    """Server event: input_audio_buffer.speech_started - VAD detected speech."""
    type: Literal["input_audio_buffer.speech_started"] = "input_audio_buffer.speech_started"
    payload: SpeechStartedPayload


class SpeechStoppedPayload(BaseModel):
    """Payload for input_audio_buffer.speech_stopped."""
    audio_end_ms: int = Field(..., description="End time of speech in session audio")


class SpeechStoppedEvent(EventBase):
    """Server event: input_audio_buffer.speech_stopped - VAD detected end of speech."""
    type: Literal["input_audio_buffer.speech_stopped"] = "input_audio_buffer.speech_stopped"
    payload: SpeechStoppedPayload


class InputAudioCommittedPayload(BaseModel):
    """Payload for input_audio_buffer.committed."""
    item_id: str = Field(..., description="ID of the committed conversation item")
    audio_start_ms: int
    audio_end_ms: int


class InputAudioCommittedEvent(EventBase):
    """Server event: input_audio_buffer.committed - utterance committed for processing."""
    type: Literal["input_audio_buffer.committed"] = "input_audio_buffer.committed"
    payload: InputAudioCommittedPayload


class ConversationItemCreatedPayload(BaseModel):
    """Payload for conversation.item.created."""
    item_id: str
    role: Literal["user", "assistant"]
    content_type: Literal["audio", "text"] = "audio"


class ConversationItemCreatedEvent(EventBase):
    """Server event: conversation.item.created - new item in conversation."""
    type: Literal["conversation.item.created"] = "conversation.item.created"
    payload: ConversationItemCreatedPayload


class ResponseCreatedPayload(BaseModel):
    """Payload for response.created."""
    response_id: str
    item_id: str


class ResponseCreatedEvent(EventBase):
    """Server event: response.created - response generation started."""
    type: Literal["response.created"] = "response.created"
    payload: ResponseCreatedPayload


class OutputAudioDeltaPayload(BaseModel):
    """Payload for response.output_audio.delta."""
    response_id: str
    item_id: str
    audio: str = Field(..., description="Base64-encoded PCM16 LE 24kHz mono audio")
    chunk_ms: int = Field(default=40, description="Chunk duration in ms")
    audio_offset_ms: int = Field(..., description="Cumulative offset in response audio")


class OutputAudioDeltaEvent(EventBase):
    """Server event: response.output_audio.delta - audio chunk."""
    type: Literal["response.output_audio.delta"] = "response.output_audio.delta"
    payload: OutputAudioDeltaPayload


class OutputAudioDonePayload(BaseModel):
    """Payload for response.output_audio.done."""
    response_id: str
    item_id: str
    total_duration_ms: int


class OutputAudioDoneEvent(EventBase):
    """Server event: response.output_audio.done - audio stream completed."""
    type: Literal["response.output_audio.done"] = "response.output_audio.done"
    payload: OutputAudioDonePayload


class ResponseDonePayload(BaseModel):
    """Payload for response.done."""
    response_id: str
    item_id: str
    status: Literal["completed", "cancelled", "failed"] = "completed"
    reason: Optional[str] = None


class ResponseDoneEvent(EventBase):
    """Server event: response.done - response generation finished."""
    type: Literal["response.done"] = "response.done"
    payload: ResponseDonePayload


class ErrorPayload(BaseModel):
    """Payload for error event."""
    code: str
    message: str
    details: Optional[dict[str, Any]] = None


class ErrorEvent(EventBase):
    """Server event: error - error occurred."""
    type: Literal["error"] = "error"
    payload: ErrorPayload


# Union of all server events
ServerEvent = Union[
    SessionCreatedEvent,
    SessionUpdatedEvent,
    SpeechStartedEvent,
    SpeechStoppedEvent,
    InputAudioCommittedEvent,
    ConversationItemCreatedEvent,
    ResponseCreatedEvent,
    OutputAudioDeltaEvent,
    OutputAudioDoneEvent,
    ResponseDoneEvent,
    ErrorEvent,
]


# =============================================================================
# Event Parsing Utilities
# =============================================================================
def parse_client_event(data: dict) -> ClientEvent:
    """Parse a client event from JSON data."""
    event_type = data.get("type")
    if event_type == "session.update":
        return SessionUpdateEvent(**data)
    elif event_type == "input_audio_buffer.append":
        return InputAudioBufferAppendEvent(**data)
    elif event_type == "response.cancel":
        return ResponseCancelEvent(**data)
    elif event_type == "conversation.item.truncate":
        return ConversationItemTruncateEvent(**data)
    else:
        raise ValueError(f"Unknown client event type: {event_type}")
