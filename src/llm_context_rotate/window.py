"""Core ContextWindow implementation."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Any

Message = dict[str, Any]
TokenCounter = Callable[[Message], int]
Summarizer = Callable[[list[Message]], str]
RotateCallback = Callable[["RotateEvent"], None]


class Strategy(Enum):
    """How the window picks messages to evict when over budget."""

    OLDEST_FIRST = "oldest_first"
    """Drop from the front of the list, ignoring role."""

    OLDEST_NON_SYSTEM = "oldest_non_system"
    """Drop the oldest message whose role is not pinned. System is pinned by default."""

    KEEP_FIRST_AND_LAST_N = "keep_first_and_last_n"
    """Keep index 0 plus the trailing N messages. Drop messages in between, oldest first."""

    SUMMARIZE_DROPPED = "summarize_dropped"
    """Evict like OLDEST_NON_SYSTEM, then hand the dropped batch to the summarizer.

    The returned summary is folded into a single synthetic
    ``{"role": "system", "content": ...}`` message kept at the top, just
    after any other pinned messages. Repeated evictions append the new
    dropped batch onto the same summary slot rather than stacking.
    """


@dataclass(frozen=True)
class RotateEvent:
    """Telemetry payload passed to ``on_rotate`` after a rotation pass."""

    dropped_count: int
    dropped_token_total: int
    strategy: Strategy


# Marker key used to find the synthetic summary message we own.
_SUMMARY_MARKER = "_llm_context_rotate_summary"


def _default_token_counter(msg: Message) -> int:
    """Cheap fallback: chars/4 of the content string. Good enough for tests
    and rough budgeting; pass your own counter for real token accounting."""
    content = msg.get("content", "")
    if not isinstance(content, str):
        # tool / multimodal payloads: count the repr length as a coarse proxy
        content = str(content)
    return len(content) // 4


class ContextWindow:
    """Stateful rolling context window.

    Append messages with ``add``. When the running token total would exceed
    ``max_tokens``, the window evicts older messages per ``strategy`` until
    it fits. Call ``snapshot`` to get a copy of the current trimmed list,
    ready to send to the model.
    """

    def __init__(
        self,
        max_tokens: int,
        strategy: Strategy = Strategy.OLDEST_NON_SYSTEM,
        token_counter: TokenCounter | None = None,
        summarizer: Summarizer | None = None,
        on_rotate: RotateCallback | None = None,
        keep_last_n: int = 4,
    ) -> None:
        if max_tokens < 0:
            raise ValueError("max_tokens must be >= 0")
        if keep_last_n < 0:
            raise ValueError("keep_last_n must be >= 0")
        if strategy is Strategy.SUMMARIZE_DROPPED and summarizer is None:
            raise ValueError("SUMMARIZE_DROPPED strategy requires a summarizer callable")
        self._max_tokens = max_tokens
        self._strategy = strategy
        self._counter: TokenCounter = token_counter or _default_token_counter
        self._summarizer = summarizer
        self._on_rotate = on_rotate
        self._keep_last_n = keep_last_n
        self._pinned_roles: set[str] = {"system"}
        self._messages: list[Message] = []

    # ---- mutation ----

    def add(self, message: Message) -> None:
        """Append a single message, then rotate to fit the budget."""
        if not isinstance(message, dict):
            raise TypeError("message must be a dict")
        self._messages.append(message)
        self._rotate_if_needed()

    def extend(self, messages: Iterable[Message]) -> None:
        """Append several messages, then rotate once at the end."""
        for m in messages:
            if not isinstance(m, dict):
                raise TypeError("message must be a dict")
            self._messages.append(m)
        self._rotate_if_needed()

    def clear(self) -> None:
        """Drop all messages. The window stays configured."""
        self._messages.clear()

    def pin(self, role: str) -> None:
        """Mark a role as pinned. Pinned roles are not evicted by
        OLDEST_NON_SYSTEM or SUMMARIZE_DROPPED."""
        if not isinstance(role, str) or not role:
            raise ValueError("role must be a non-empty string")
        self._pinned_roles.add(role)

    def unpin(self, role: str) -> None:
        """Stop pinning the given role. ``system`` can be unpinned too."""
        self._pinned_roles.discard(role)

    def set_budget(self, new_max: int) -> None:
        """Replace the token budget and re-run rotation against the new cap."""
        if new_max < 0:
            raise ValueError("new_max must be >= 0")
        self._max_tokens = new_max
        self._rotate_if_needed()

    # ---- introspection ----

    def snapshot(self) -> list[Message]:
        """Return a copy of the current message list, ready to hand to the
        model. The internal list is never returned directly; mutating the
        returned list (or the dicts in it) does not affect the window.

        The private ``_SUMMARY_MARKER`` bookkeeping key the window uses to
        track its synthetic summary message is stripped from the returned
        copies, so the result contains only caller-facing fields and stays
        valid for provider APIs that reject unknown message fields."""
        out: list[Message] = []
        for m in self._messages:
            if _SUMMARY_MARKER in m:
                m = {k: v for k, v in m.items() if k != _SUMMARY_MARKER}
            else:
                m = dict(m)
            out.append(m)
        return out

    def token_count(self) -> int:
        """Sum the token counter across the current message list."""
        return sum(self._counter(m) for m in self._messages)

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    @property
    def strategy(self) -> Strategy:
        return self._strategy

    @property
    def pinned_roles(self) -> frozenset[str]:
        return frozenset(self._pinned_roles)

    def __len__(self) -> int:
        return len(self._messages)

    # ---- rotation ----

    def _rotate_if_needed(self) -> None:
        total = self.token_count()
        if total <= self._max_tokens:
            return

        if self._strategy is Strategy.OLDEST_FIRST:
            dropped = self._rotate_oldest_first()
        elif self._strategy is Strategy.OLDEST_NON_SYSTEM:
            dropped = self._rotate_oldest_non_pinned()
        elif self._strategy is Strategy.KEEP_FIRST_AND_LAST_N:
            dropped = self._rotate_keep_first_and_last_n()
        elif self._strategy is Strategy.SUMMARIZE_DROPPED:
            dropped = self._rotate_summarize_dropped()
        else:  # pragma: no cover - enum is closed
            raise ValueError(f"unknown strategy: {self._strategy!r}")

        if dropped and self._on_rotate is not None:
            total_dropped_tokens = sum(self._counter(m) for m in dropped)
            self._on_rotate(
                RotateEvent(
                    dropped_count=len(dropped),
                    dropped_token_total=total_dropped_tokens,
                    strategy=self._strategy,
                )
            )

    def _rotate_oldest_first(self) -> list[Message]:
        dropped: list[Message] = []
        while self._messages and self.token_count() > self._max_tokens:
            dropped.append(self._messages.pop(0))
        return dropped

    def _rotate_oldest_non_pinned(self) -> list[Message]:
        dropped: list[Message] = []
        while self.token_count() > self._max_tokens:
            idx = self._first_non_pinned_index()
            if idx is None:
                # nothing left to evict
                break
            dropped.append(self._messages.pop(idx))
        return dropped

    def _rotate_keep_first_and_last_n(self) -> list[Message]:
        dropped: list[Message] = []
        # Always preserve index 0 (if any) and the trailing keep_last_n.
        while self.token_count() > self._max_tokens:
            n = len(self._messages)
            # Boundary: with 1 + keep_last_n or fewer messages, nothing in
            # the middle to drop. Fall back to dropping the trailing window
            # from its head so we make forward progress.
            if n <= 1 + self._keep_last_n:
                # last-resort: drop the message right after the pinned head
                if n >= 2:
                    dropped.append(self._messages.pop(1))
                elif n == 1:
                    dropped.append(self._messages.pop(0))
                else:
                    break
                continue
            # drop the message just after index 0 (oldest middle message)
            dropped.append(self._messages.pop(1))
        return dropped

    def _rotate_summarize_dropped(self) -> list[Message]:
        dropped = self._rotate_oldest_non_pinned()
        if not dropped:
            return dropped
        assert self._summarizer is not None  # checked in __init__
        new_summary = self._summarizer(dropped)
        if not isinstance(new_summary, str):
            raise TypeError("summarizer must return a string")
        self._install_summary(new_summary, dropped)
        # Adding the summary may itself bust the budget; do a follow-up
        # rotation but skip re-summarizing to avoid recursion.
        if self.token_count() > self._max_tokens:
            extra = self._rotate_oldest_non_pinned()
            dropped = dropped + extra
        return dropped

    # ---- helpers ----

    def _first_non_pinned_index(self) -> int | None:
        for i, m in enumerate(self._messages):
            if m.get("role") not in self._pinned_roles:
                return i
        return None

    def _find_summary_index(self) -> int | None:
        for i, m in enumerate(self._messages):
            if m.get(_SUMMARY_MARKER) is True:
                return i
        return None

    def _install_summary(self, new_summary_text: str, dropped: list[Message]) -> None:
        """Place (or update) the single summary message at the top of the
        window, after any pre-existing pinned messages. If a summary slot
        already exists, append the new chunk to its content instead of
        adding a second summary."""
        existing = self._find_summary_index()
        if existing is not None:
            current = self._messages[existing].get("content", "")
            combined = f"{current}\n{new_summary_text}" if current else new_summary_text
            self._messages[existing] = {
                "role": "system",
                "content": combined,
                _SUMMARY_MARKER: True,
            }
            return

        summary_msg: Message = {
            "role": "system",
            "content": new_summary_text,
            _SUMMARY_MARKER: True,
        }
        # find the first message that is not pinned, insert summary right
        # before it so all pinned heads stay at the top
        idx = self._first_non_pinned_index()
        insert_at = idx if idx is not None else len(self._messages)
        self._messages.insert(insert_at, summary_msg)
        # Pin the summary itself so future rotations do not evict it.
        # We achieve this by relying on its role being "system" (already
        # in pinned_roles by default). If the caller unpinned system, the
        # summary will rotate like any other system message, which matches
        # what they asked for.
        # Bookkeeping: avoid unused-arg warnings on dropped.
        _ = dropped
