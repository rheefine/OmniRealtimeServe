"""Conversation state management for S2S sessions.

Tracks conversation items (user audio, assistant responses) and handles
truncation for barge-in scenarios.
"""
from dataclasses import dataclass, field
from typing import Literal, Optional
from uuid import uuid4
import numpy as np


@dataclass
class ConversationItem:
    """A single item in the conversation history."""
    item_id: str = field(default_factory=lambda: str(uuid4()))
    role: Literal["user", "assistant"] = "user"
    content_type: Literal["audio", "text"] = "audio"

    # Audio content (for user turns)
    audio_data: Optional[np.ndarray] = None
    audio_start_ms: int = 0
    audio_end_ms: int = 0

    # For assistant responses
    response_id: Optional[str] = None
    audio_tokens: list[int] = field(default_factory=list)

    # Truncation tracking (for barge-in)
    truncated_at_ms: Optional[int] = None  # None = not truncated
    is_valid: bool = True

    def truncate(self, offset_ms: int) -> None:
        """Truncate this item at the given offset (for barge-in)."""
        self.truncated_at_ms = offset_ms
        # Don't invalidate, just mark where it was truncated
        # Subsequent context should only use audio up to this point

    @property
    def effective_duration_ms(self) -> int:
        """Get effective duration considering truncation."""
        if self.truncated_at_ms is not None:
            return self.truncated_at_ms
        return self.audio_end_ms - self.audio_start_ms


@dataclass
class ConversationState:
    """
    Manages conversation history for context building.

    Tracks:
    - User utterances (audio items)
    - Assistant responses (with audio tokens)
    - Truncation state for barge-in handling
    """
    items: list[ConversationItem] = field(default_factory=list)
    current_response: Optional[ConversationItem] = None
    system_instructions: str = ""

    def add_user_item(
        self,
        audio_data: np.ndarray,
        audio_start_ms: int,
        audio_end_ms: int
    ) -> ConversationItem:
        """Add a committed user utterance to conversation."""
        item = ConversationItem(
            role="user",
            content_type="audio",
            audio_data=audio_data,
            audio_start_ms=audio_start_ms,
            audio_end_ms=audio_end_ms,
        )
        self.items.append(item)
        return item

    def start_response(self, response_id: str) -> ConversationItem:
        """Start a new assistant response."""
        item = ConversationItem(
            role="assistant",
            content_type="audio",
            response_id=response_id,
        )
        self.current_response = item
        return item

    def finish_response(self, audio_tokens: list[int] = None, duration_ms: int = 0) -> Optional[ConversationItem]:
        """Complete the current response and add to history."""
        if self.current_response is None:
            return None

        if audio_tokens:
            self.current_response.audio_tokens = audio_tokens
        self.current_response.audio_end_ms = duration_ms
        self.items.append(self.current_response)

        finished = self.current_response
        self.current_response = None
        return finished

    def cancel_response(self) -> Optional[ConversationItem]:
        """Cancel the current response (barge-in)."""
        cancelled = self.current_response
        self.current_response = None
        return cancelled

    def truncate_item(self, item_id: str, offset_ms: int) -> bool:
        """
        Truncate an item at the given offset.

        Returns True if item was found and truncated.
        """
        # Check current response first
        if self.current_response and self.current_response.item_id == item_id:
            self.current_response.truncate(offset_ms)
            return True

        # Check history
        for item in self.items:
            if item.item_id == item_id:
                item.truncate(offset_ms)
                return True

        return False

    def get_context_items(self, max_items: int = 10) -> list[ConversationItem]:
        """
        Get recent conversation items for context building.

        Returns items with truncation considered.
        """
        # Get last N valid items
        valid_items = [item for item in self.items if item.is_valid]
        return valid_items[-max_items:]

    def clear(self) -> None:
        """Clear conversation history."""
        self.items.clear()
        self.current_response = None
