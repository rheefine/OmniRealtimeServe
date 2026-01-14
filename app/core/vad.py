"""Voice Activity Detection (VAD) with RMS-based energy threshold.

Implements naive energy-based VAD with hysteresis as specified in v0.1:
- RMS calculation on normalized PCM16 frames
- Hysteresis: start at -42 dBFS, stop at -45 dBFS
- Prefix padding to capture audio before speech_started
- Minimum speech/silence duration thresholds
"""
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import numpy as np

from ..config import (
    INPUT_SAMPLE_RATE,
    VAD_FRAME_MS,
    VAD_FRAME_SAMPLES,
    VAD_SPEECH_THRESHOLD_DBFS,
    VAD_HYSTERESIS_DB,
    VAD_MIN_SPEECH_FRAMES,
    VAD_MIN_SILENCE_FRAMES,
    VAD_PREFIX_FRAMES,
    VAD_MAX_UTTERANCE_FRAMES,
)


class VADState(Enum):
    """VAD state machine states."""
    IDLE = "idle"  # Waiting for speech
    SPEECH_PENDING = "speech_pending"  # Detected energy, waiting for min_speech
    SPEECH = "speech"  # Confirmed speech
    SILENCE_PENDING = "silence_pending"  # Detected silence, waiting for min_silence


@dataclass
class VADEvent:
    """Event emitted by VAD processor."""
    type: str  # "speech_started", "speech_stopped", "committed"
    audio_ms: int  # Position in session audio
    audio_data: Optional[np.ndarray] = None  # For committed events


@dataclass
class VADProcessor:
    """
    RMS-based Voice Activity Detection processor.

    State machine:
    IDLE -> SPEECH_PENDING (energy > start_threshold)
    SPEECH_PENDING -> SPEECH (min_speech_frames met)
    SPEECH_PENDING -> IDLE (energy drops before min_speech)
    SPEECH -> SILENCE_PENDING (energy < stop_threshold)
    SILENCE_PENDING -> SPEECH (energy rises again)
    SILENCE_PENDING -> IDLE (min_silence_frames met -> emit committed)
    """

    sample_rate: int = INPUT_SAMPLE_RATE
    frame_ms: int = VAD_FRAME_MS
    speech_threshold_dbfs: float = VAD_SPEECH_THRESHOLD_DBFS
    hysteresis_db: float = VAD_HYSTERESIS_DB
    min_speech_frames: int = VAD_MIN_SPEECH_FRAMES
    min_silence_frames: int = VAD_MIN_SILENCE_FRAMES
    prefix_frames: int = VAD_PREFIX_FRAMES
    max_utterance_frames: int = VAD_MAX_UTTERANCE_FRAMES

    # Internal state
    state: VADState = field(default=VADState.IDLE, init=False)
    frame_count: int = field(default=0, init=False)
    speech_start_frame: int = field(default=0, init=False)
    silence_start_frame: int = field(default=0, init=False)
    pending_speech_frames: int = field(default=0, init=False)
    pending_silence_frames: int = field(default=0, init=False)

    # Audio buffer (ring buffer for prefix padding)
    prefix_buffer: deque = field(default_factory=lambda: deque(maxlen=VAD_PREFIX_FRAMES), init=False)

    # Accumulated speech audio
    speech_audio: list = field(default_factory=list, init=False)

    # Session audio position tracking (in ms)
    session_audio_ms: int = field(default=0, init=False)

    def __post_init__(self):
        """Calculate derived thresholds."""
        self.start_threshold_dbfs = self.speech_threshold_dbfs
        self.stop_threshold_dbfs = self.speech_threshold_dbfs - self.hysteresis_db
        self.frame_samples = self.sample_rate * self.frame_ms // 1000

    def reset(self):
        """Reset VAD state."""
        self.state = VADState.IDLE
        self.frame_count = 0
        self.speech_start_frame = 0
        self.silence_start_frame = 0
        self.pending_speech_frames = 0
        self.pending_silence_frames = 0
        self.prefix_buffer.clear()
        self.speech_audio.clear()
        self.session_audio_ms = 0

    def _compute_rms_dbfs(self, pcm16_frame: np.ndarray) -> float:
        """
        Compute RMS in dBFS from PCM16 frame.

        PCM16 range: -32768 to 32767
        Normalize to float [-1, 1], then compute RMS.
        dBFS = 20 * log10(RMS)
        """
        if len(pcm16_frame) == 0:
            return -100.0  # Silent

        # Normalize to [-1, 1]
        normalized = pcm16_frame.astype(np.float32) / 32768.0

        # Compute RMS
        rms = np.sqrt(np.mean(normalized ** 2))

        if rms < 1e-10:
            return -100.0  # Very quiet, avoid log(0)

        # Convert to dBFS
        dbfs = 20.0 * np.log10(rms)
        return dbfs

    def _is_speech(self, dbfs: float, current_state: VADState) -> bool:
        """Check if energy level indicates speech, considering hysteresis."""
        if current_state in (VADState.IDLE, VADState.SPEECH_PENDING):
            # Use start threshold
            return dbfs >= self.start_threshold_dbfs
        else:
            # Use stop threshold (with hysteresis)
            return dbfs >= self.stop_threshold_dbfs

    def process_frame(self, pcm16_frame: np.ndarray) -> list[VADEvent]:
        """
        Process a single audio frame.

        Args:
            pcm16_frame: PCM16 audio frame (320 samples for 20ms @ 16kHz)

        Returns:
            List of VAD events (may be empty)
        """
        events = []
        frame_ms = self.frame_count * self.frame_ms

        # Compute energy
        dbfs = self._compute_rms_dbfs(pcm16_frame)
        is_speech = self._is_speech(dbfs, self.state)

        # State machine transitions
        if self.state == VADState.IDLE:
            # Store in prefix buffer
            self.prefix_buffer.append(pcm16_frame.copy())

            if is_speech:
                self.state = VADState.SPEECH_PENDING
                self.pending_speech_frames = 1
                self.speech_start_frame = self.frame_count

        elif self.state == VADState.SPEECH_PENDING:
            # Still building up prefix
            self.prefix_buffer.append(pcm16_frame.copy())

            if is_speech:
                self.pending_speech_frames += 1
                if self.pending_speech_frames >= self.min_speech_frames:
                    # Confirmed speech - emit speech_started
                    self.state = VADState.SPEECH

                    # Calculate speech start position including prefix
                    prefix_offset_ms = len(self.prefix_buffer) * self.frame_ms
                    speech_start_ms = max(0, frame_ms - prefix_offset_ms)

                    events.append(VADEvent(
                        type="speech_started",
                        audio_ms=speech_start_ms
                    ))

                    # Add prefix buffer to speech audio
                    self.speech_audio.extend(list(self.prefix_buffer))
                    self.prefix_buffer.clear()
            else:
                # Energy dropped before min_speech
                self.state = VADState.IDLE
                self.pending_speech_frames = 0

        elif self.state == VADState.SPEECH:
            # Accumulate audio
            self.speech_audio.append(pcm16_frame.copy())

            # Check for max utterance
            utterance_frames = len(self.speech_audio)
            if utterance_frames >= self.max_utterance_frames:
                # Force commit
                return self._emit_committed(frame_ms, events, force=True)

            if not is_speech:
                self.state = VADState.SILENCE_PENDING
                self.silence_start_frame = self.frame_count
                self.pending_silence_frames = 1

        elif self.state == VADState.SILENCE_PENDING:
            # Still accumulate audio (silence is part of utterance for now)
            self.speech_audio.append(pcm16_frame.copy())

            # Check for max utterance
            utterance_frames = len(self.speech_audio)
            if utterance_frames >= self.max_utterance_frames:
                return self._emit_committed(frame_ms, events, force=True)

            if is_speech:
                # Speech resumed
                self.state = VADState.SPEECH
                self.pending_silence_frames = 0
            else:
                self.pending_silence_frames += 1
                if self.pending_silence_frames >= self.min_silence_frames:
                    # Turn ended - emit speech_stopped and committed
                    return self._emit_committed(frame_ms, events, force=False)

        self.frame_count += 1
        self.session_audio_ms = self.frame_count * self.frame_ms
        return events

    def _emit_committed(self, frame_ms: int, events: list[VADEvent], force: bool) -> list[VADEvent]:
        """Emit speech_stopped and committed events."""
        # Trim trailing silence from speech_audio (keep some but not all)
        if not force and self.pending_silence_frames > 0:
            # Remove the silence frames (they'll be reprocessed if needed)
            trim_frames = min(self.pending_silence_frames, len(self.speech_audio))
            if trim_frames > 0:
                self.speech_audio = self.speech_audio[:-trim_frames]

        # Calculate positions
        speech_start_ms = (self.speech_start_frame - len(list(self.prefix_buffer))) * self.frame_ms
        speech_start_ms = max(0, speech_start_ms)
        speech_end_ms = speech_start_ms + len(self.speech_audio) * self.frame_ms

        # Emit speech_stopped
        events.append(VADEvent(
            type="speech_stopped",
            audio_ms=speech_end_ms
        ))

        # Concatenate speech audio
        if self.speech_audio:
            audio_data = np.concatenate(self.speech_audio)
        else:
            audio_data = np.array([], dtype=np.int16)

        # Emit committed with audio data
        events.append(VADEvent(
            type="committed",
            audio_ms=speech_end_ms,
            audio_data=audio_data
        ))

        # Reset state
        self.state = VADState.IDLE
        self.pending_speech_frames = 0
        self.pending_silence_frames = 0
        self.speech_audio.clear()

        self.frame_count += 1
        self.session_audio_ms = self.frame_count * self.frame_ms

        return events

    def process_audio(self, pcm16_audio: np.ndarray) -> list[VADEvent]:
        """
        Process audio chunk that may contain multiple frames.

        Args:
            pcm16_audio: PCM16 audio data

        Returns:
            List of VAD events
        """
        events = []
        num_samples = len(pcm16_audio)
        offset = 0

        while offset + self.frame_samples <= num_samples:
            frame = pcm16_audio[offset:offset + self.frame_samples]
            frame_events = self.process_frame(frame)
            events.extend(frame_events)
            offset += self.frame_samples

        return events

    def force_commit(self) -> list[VADEvent]:
        """Force commit any pending speech (e.g., on session end)."""
        if self.state in (VADState.SPEECH, VADState.SILENCE_PENDING) and self.speech_audio:
            return self._emit_committed(self.session_audio_ms, [], force=True)
        return []
