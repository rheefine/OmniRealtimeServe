"""Audio format DTOs."""
from typing import Literal
from pydantic import BaseModel, Field


class AudioFormat(BaseModel):
    """Audio format specification."""
    type: Literal["pcm16"] = "pcm16"
    sample_rate_hz: int = Field(..., description="Sample rate in Hz")
    channels: Literal[1] = 1


class InputAudioFormat(AudioFormat):
    """Input audio format (client -> server)."""
    sample_rate_hz: int = 16000


class OutputAudioFormat(AudioFormat):
    """Output audio format (server -> client)."""
    sample_rate_hz: int = 24000


class TurnDetectionConfig(BaseModel):
    """Server-side VAD configuration."""
    mode: Literal["server_vad"] = "server_vad"
    frame_ms: int = Field(default=20, description="VAD frame size in ms")
    speech_threshold_dbfs: float = Field(default=-38.0, description="Speech start threshold in dBFS")
    hysteresis_db: float = Field(default=3.0, description="Hysteresis for speech detection")
    min_speech_ms: int = Field(default=200, description="Minimum speech duration in ms")
    min_silence_ms: int = Field(default=600, description="Minimum silence for turn end in ms")
    prefix_padding_ms: int = Field(default=120, description="Audio prefix before speech_started")
    max_utterance_ms: int = Field(default=12000, description="Maximum utterance duration in ms")
