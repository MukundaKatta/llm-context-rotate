"""llm-context-rotate - stateful rolling context window for long LLM chats.

Long-running chat sessions blow past the model context window. This
library is a small, stateful manager: you ``add()`` messages as they
happen, and the window evicts old ones so the running token total stays
under a budget. Pick the eviction strategy.

    from llm_context_rotate import ContextWindow, Strategy

    cw = ContextWindow(
        max_tokens=8000,
        strategy=Strategy.OLDEST_NON_SYSTEM,
    )
    cw.add({"role": "system", "content": "You are helpful."})
    cw.add({"role": "user", "content": "hi"})
    cw.add({"role": "assistant", "content": "hello"})

    messages_to_send = cw.snapshot()

Four built-in strategies: ``OLDEST_FIRST``, ``OLDEST_NON_SYSTEM`` (default),
``KEEP_FIRST_AND_LAST_N``, ``SUMMARIZE_DROPPED``. Bring your own token
counter and (optionally) a summarizer that turns dropped messages into a
single rolling summary.

Siblings: ``agentfit`` (one-shot truncate), ``llm-prompt-compress``
(token reduction), ``llm-token-estimate`` (count).
"""

from llm_context_rotate.window import (
    ContextWindow,
    RotateEvent,
    Strategy,
)

__version__ = "0.1.0"

__all__ = [
    "ContextWindow",
    "RotateEvent",
    "Strategy",
    "__version__",
]
