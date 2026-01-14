"""Session-related DTOs."""
from typing import Any, Optional
from pydantic import BaseModel, Field

from .audio import InputAudioFormat, OutputAudioFormat, TurnDetectionConfig


class SessionConfig(BaseModel):
    """Session configuration sent in session.update."""
    input_audio_format: InputAudioFormat = Field(default_factory=InputAudioFormat)
    output_audio_format: OutputAudioFormat = Field(default_factory=OutputAudioFormat)
    turn_detection: TurnDetectionConfig = Field(default_factory=TurnDetectionConfig)
    instructions: str = Field(default="", description="System prompt / style instructions")
    voice: Optional[str] = Field(default="fkms", description="Voice ID (fkms/mhwj)")
    metadata: dict[str, Any] = Field(default_factory=dict)


class SessionState(BaseModel):
    """Current session state."""
    session_id: str
    config: SessionConfig
    is_active: bool = True
