# llm-context-rotate

[![PyPI](https://img.shields.io/pypi/v/llm-context-rotate.svg)](https://pypi.org/project/llm-context-rotate/)
[![Python](https://img.shields.io/pypi/pyversions/llm-context-rotate.svg)](https://pypi.org/project/llm-context-rotate/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Stateful rolling context window for long LLM chats.**

Long-running chat sessions blow past the model context window. This library
is a small, stateful manager: you `add()` messages as they happen, and the
window evicts old ones so the running token total stays under a budget you
set. You pick the eviction strategy. Zero runtime deps.

## Install

```bash
pip install llm-context-rotate
```

## Use

```python
from llm_context_rotate import ContextWindow, Strategy

cw = ContextWindow(
    max_tokens=8000,
    strategy=Strategy.OLDEST_NON_SYSTEM,
)

cw.add({"role": "system", "content": "You are helpful."})
cw.add({"role": "user", "content": "hi"})
cw.add({"role": "assistant", "content": "hello"})
# ... 1000 more turns ...

messages_to_send = cw.snapshot()
# system message kept, oldest non-system turns evicted to fit max_tokens
```

`snapshot()` returns a fresh copy of the trimmed list, ready to hand to
the model. The internal list is never exposed.

## Strategies

### `OLDEST_FIRST`

Evict from the front of the list without regard to role. Simplest. Use when
there is no system prompt or you want a true FIFO ring.

```python
cw = ContextWindow(max_tokens=400, strategy=Strategy.OLDEST_FIRST)
```

### `OLDEST_NON_SYSTEM` (default)

Evict the oldest message whose role is not `system`. System messages stay
pinned at the top, all other turns rotate.

```python
cw = ContextWindow(max_tokens=400, strategy=Strategy.OLDEST_NON_SYSTEM)
cw.add({"role": "system", "content": "You are helpful."})
# system stays even after 1000 turns
```

### `KEEP_FIRST_AND_LAST_N`

Keep the first message (typically the system prompt) plus the last N
messages. Older middle turns get dropped first. Pass `keep_last_n`.

```python
cw = ContextWindow(
    max_tokens=400,
    strategy=Strategy.KEEP_FIRST_AND_LAST_N,
    keep_last_n=10,
)
```

### `SUMMARIZE_DROPPED`

When eviction is needed, hand the dropped messages to a summarizer
function. The returned string is inserted once as a synthetic
`{"role": "system", "content": "<summary>"}` right after any pinned
messages. Further evictions add to the same summary slot rather than
stacking summaries.

```python
def my_summarize(dropped: list[dict]) -> str:
    # call your favorite small model here
    return f"Earlier the user asked about {len(dropped)} topics."

cw = ContextWindow(
    max_tokens=400,
    strategy=Strategy.SUMMARIZE_DROPPED,
    summarizer=my_summarize,
)
```

## Custom token counter

By default the counter is `len(content) // 4` (a cheap chars/4 heuristic).
For real token accounting, pass your own.

```python
import tiktoken

enc = tiktoken.encoding_for_model("gpt-4o")

def count(msg: dict) -> int:
    return len(enc.encode(msg["content"]))

cw = ContextWindow(max_tokens=8000, token_counter=count)
```

The counter receives the full message dict, so it can include role overhead
if it wants.

## Pinning extra roles

By default messages with `role == "system"` are pinned and never evicted by
`OLDEST_NON_SYSTEM` or `SUMMARIZE_DROPPED`. Add more pinned roles.

```python
cw.pin("tool_result")
cw.pin("developer")
```

## Rotation telemetry

Pass `on_rotate` to get a `RotateEvent` each time the window drops one or
more messages.

```python
from llm_context_rotate import RotateEvent

def log_rotate(ev: RotateEvent) -> None:
    print(f"dropped {ev.dropped_count} msgs, {ev.dropped_token_total} tokens, via {ev.strategy.name}")

cw = ContextWindow(max_tokens=400, on_rotate=log_rotate)
```

## Re-evaluating the budget

```python
cw.set_budget(2000)   # re-runs the rotation pass against the new cap
cw.token_count()      # current total
cw.clear()            # reset to empty
```

## Siblings in the agent stack

- [`agentfit`](https://pypi.org/project/agentfit/) — one-shot context
  truncation for a single LLM call.
- [`llm-prompt-compress`](https://pypi.org/project/llm-prompt-compress/) —
  token-aware compression of long prompts.
- [`llm-token-estimate`](https://pypi.org/project/llm-token-estimate/) —
  count tokens for a string or message list.

`llm-context-rotate` is the stateful piece: it holds the running history
across many turns and trims as it grows.

## License

MIT
