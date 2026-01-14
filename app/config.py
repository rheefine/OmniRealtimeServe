"""Configuration constants for Realtime S2S Server (v0.1)."""
from pathlib import Path
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings from environment variables."""

    # Model paths
    model_root: Path = Path("models")
    model_dir: Path = Path("models/current")
    model_cache: Path = Path("models/cache")
    hf_home: Path = Path("models/hf")
    encoder_audio_config: Path = Path("app/inference/config/encoder/audio_config.json")
    encoder_audio_processor: Path = Path(
        "app/inference/config/encoder/weights/qwen2-audio-encoder-from-qwen2-audio-7b-instruct"
    )

    # Server settings
    host: str = "0.0.0.0"
    port: int = 8000
    ws_path: str = "/ws"

    # Device settings
    device: str = "cuda"
    dtype: str = "float16"

    # Default voice
    default_voice: str = "fkms"
    default_instructions: str = (
        "사용자의 질문에 대한 답을 음성으로 출력해. "
        "assistant_transcript에는 한 문장으로만 간단히 답하고, "
        "assistant_transcript가 끝나면 바로 audio_decoder_call을 시작해. "
        "assistant_transcript와 음성 내용은 동일해야 해. "
        "다른 텍스트나 설명, 생각 출력은 금지."
    )

    class Config:
        env_prefix = "S2S_"
        env_file = ".env"


# =============================================================================
# Audio I/O Constants (v0.1 hardcoded)
# =============================================================================
# Input audio: PCM16 LE, mono, 16kHz
INPUT_SAMPLE_RATE = 16000
INPUT_CHANNELS = 1
INPUT_CHUNK_MS = 20  # Recommended chunk size
INPUT_CHUNK_SAMPLES = INPUT_SAMPLE_RATE * INPUT_CHUNK_MS // 1000  # 320 samples
INPUT_CHUNK_BYTES = INPUT_CHUNK_SAMPLES * 2  # 640 bytes (PCM16)

# Output audio: PCM16 LE, mono, 24kHz
OUTPUT_SAMPLE_RATE = 24000
OUTPUT_CHANNELS = 1
OUTPUT_CHUNK_MS = 40  # Chunk size for streaming
OUTPUT_CHUNK_SAMPLES = OUTPUT_SAMPLE_RATE * OUTPUT_CHUNK_MS // 1000  # 960 samples
OUTPUT_CHUNK_BYTES = OUTPUT_CHUNK_SAMPLES * 2  # 1920 bytes (PCM16)


# =============================================================================
# VAD Constants (v0.1 hardcoded)
# =============================================================================
VAD_FRAME_MS = 20
VAD_SPEECH_THRESHOLD_DBFS = -38.0  # dBFS
VAD_HYSTERESIS_DB = 3.0  # Start at -42, stop at -45 dBFS
VAD_MIN_SPEECH_MS = 200
VAD_MIN_SILENCE_MS = 600  # Turn end threshold
VAD_PREFIX_PADDING_MS = 120  # Audio before speech_started
VAD_MAX_UTTERANCE_MS = 12000  # Force commit after this


# =============================================================================
# Streaming Decode Constants (v0.1 hardcoded)
# =============================================================================
DECODE_TRIGGER_MS = 120  # Token accumulation interval
BATCH_DECODE_MIN_MS = 240  # Minimum tokens before batch decode
MAX_PENDING_OUTPUT_MS = 800  # Output queue delay limit


# =============================================================================
# LLM Generation Constants
# =============================================================================
MAX_NEW_TOKENS = 2048
TEMPERATURE = 0.7
AUDIO_ONLY_OUTPUT = False  # Allow mixed output (transcript + audio) by default


# =============================================================================
# Queue Size Limits (backpressure)
# =============================================================================
INPUT_QUEUE_MAX_SIZE = 100  # Max audio chunks in input queue
COMMIT_QUEUE_MAX_SIZE = 5  # Max committed utterances waiting
OUTPUT_QUEUE_MAX_SIZE = 50  # Max events in output queue


# =============================================================================
# Derived Constants
# =============================================================================
# VAD frame size in samples
VAD_FRAME_SAMPLES = INPUT_SAMPLE_RATE * VAD_FRAME_MS // 1000  # 320 samples

# Prefix padding in frames
VAD_PREFIX_FRAMES = VAD_PREFIX_PADDING_MS // VAD_FRAME_MS  # 8 frames

# Min speech frames
VAD_MIN_SPEECH_FRAMES = VAD_MIN_SPEECH_MS // VAD_FRAME_MS  # 6 frames

# Min silence frames for turn end
VAD_MIN_SILENCE_FRAMES = VAD_MIN_SILENCE_MS // VAD_FRAME_MS  # 22.5 -> 23 frames

# Max utterance frames
VAD_MAX_UTTERANCE_FRAMES = VAD_MAX_UTTERANCE_MS // VAD_FRAME_MS  # 600 frames


# =============================================================================
# Token Constants (will be set after loading tokenizer)
# =============================================================================
AUDIO_TOKEN_START = "<|discrete_audio_start|>"
AUDIO_TOKEN_END = "<|discrete_audio_end|>"
AUDIO_PAD_TOKEN = "<|AUDIO_PAD|>"
DISCRETE_AUDIO_PAD_TOKEN = "<|DISCRETE_AUDIO_PAD|>"


settings = Settings()
