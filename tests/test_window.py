import pytest

from llm_context_rotate import ContextWindow, RotateEvent, Strategy

# ---------- helpers ----------


def _msg(role: str, content: str) -> dict:
    return {"role": role, "content": content}


def _by_4(msg: dict) -> int:
    return len(msg["content"]) // 4


# ---------- construction + defaults ----------


def test_default_strategy_is_oldest_non_system():
    cw = ContextWindow(max_tokens=100)
    assert cw.strategy is Strategy.OLDEST_NON_SYSTEM


def test_default_token_counter_uses_chars_over_four():
    cw = ContextWindow(max_tokens=100)
    cw.add(_msg("user", "x" * 40))  # 10 tokens
    assert cw.token_count() == 10


def test_custom_token_counter_is_used():
    seen: list[dict] = []

    def counter(msg: dict) -> int:
        seen.append(msg)
        return 1  # every msg counts as exactly one token

    cw = ContextWindow(max_tokens=3, token_counter=counter)
    cw.add(_msg("user", "abc"))
    cw.add(_msg("assistant", "def"))
    assert cw.token_count() == 2
    assert seen, "counter was not called"


def test_negative_max_tokens_rejected():
    with pytest.raises(ValueError):
        ContextWindow(max_tokens=-1)


def test_summarize_strategy_requires_summarizer():
    with pytest.raises(ValueError):
        ContextWindow(max_tokens=100, strategy=Strategy.SUMMARIZE_DROPPED)


def test_add_rejects_non_dict():
    cw = ContextWindow(max_tokens=100)
    with pytest.raises(TypeError):
        cw.add("not a dict")  # type: ignore[arg-type]


# ---------- snapshot semantics ----------


def test_snapshot_returns_a_copy_not_internal_list():
    cw = ContextWindow(max_tokens=100)
    cw.add(_msg("user", "hello"))
    snap = cw.snapshot()
    snap.append(_msg("user", "injected"))
    # mutating the snapshot must not affect the window
    assert len(cw.snapshot()) == 1
    assert len(cw) == 1


def test_empty_window_snapshot_and_count():
    cw = ContextWindow(max_tokens=100)
    assert cw.snapshot() == []
    assert cw.token_count() == 0
    assert len(cw) == 0


# ---------- OLDEST_FIRST ----------


def test_oldest_first_drops_from_front_regardless_of_role():
    # custom counter: every msg = 10 tokens, budget = 25 -> keep 2 newest
    cw = ContextWindow(
        max_tokens=25,
        strategy=Strategy.OLDEST_FIRST,
        token_counter=lambda m: 10,
    )
    cw.add(_msg("system", "S"))
    cw.add(_msg("user", "U1"))
    cw.add(_msg("assistant", "A1"))
    snap = cw.snapshot()
    assert len(snap) == 2
    # system was dropped because OLDEST_FIRST ignores role
    assert snap[0]["content"] == "U1"
    assert snap[1]["content"] == "A1"


# ---------- OLDEST_NON_SYSTEM ----------


def test_oldest_non_system_preserves_system_message():
    cw = ContextWindow(
        max_tokens=25,
        strategy=Strategy.OLDEST_NON_SYSTEM,
        token_counter=lambda m: 10,
    )
    cw.add(_msg("system", "S"))
    cw.add(_msg("user", "U1"))
    cw.add(_msg("assistant", "A1"))
    cw.add(_msg("user", "U2"))
    snap = cw.snapshot()
    # system must be present
    assert snap[0]["role"] == "system"
    # total fits the budget
    assert cw.token_count() <= 25


def test_oldest_non_system_with_multiple_pinned_roles():
    cw = ContextWindow(
        max_tokens=20,
        strategy=Strategy.OLDEST_NON_SYSTEM,
        token_counter=lambda m: 10,
    )
    cw.pin("tool_result")
    cw.add(_msg("system", "S"))
    cw.add(_msg("tool_result", "TR"))
    cw.add(_msg("user", "U1"))
    cw.add(_msg("assistant", "A1"))
    snap = cw.snapshot()
    roles = [m["role"] for m in snap]
    assert "system" in roles
    assert "tool_result" in roles


def test_pin_rejects_empty_role():
    cw = ContextWindow(max_tokens=10)
    with pytest.raises(ValueError):
        cw.pin("")


def test_unpin_lets_system_rotate():
    cw = ContextWindow(
        max_tokens=10,
        strategy=Strategy.OLDEST_NON_SYSTEM,
        token_counter=lambda m: 10,
    )
    cw.unpin("system")
    cw.add(_msg("system", "S"))
    cw.add(_msg("user", "U1"))
    # only one message fits at 10 tokens; system should have been allowed to leave
    snap = cw.snapshot()
    assert len(snap) == 1
    assert snap[0]["role"] == "user"


# ---------- KEEP_FIRST_AND_LAST_N ----------


def test_keep_first_and_last_n_keeps_head_plus_tail():
    cw = ContextWindow(
        max_tokens=40,
        strategy=Strategy.KEEP_FIRST_AND_LAST_N,
        token_counter=lambda m: 10,
        keep_last_n=2,
    )
    cw.add(_msg("system", "S"))
    for i in range(6):
        cw.add(_msg("user", f"U{i}"))
    snap = cw.snapshot()
    # head + last 2 = at most 3 messages (fits in 30 of the 40 token budget)
    # the head is always preserved, the last 2 are preserved
    assert snap[0]["content"] == "S"
    last_two_contents = [m["content"] for m in snap[-2:]]
    assert last_two_contents == ["U4", "U5"]
    assert cw.token_count() <= 40


# ---------- SUMMARIZE_DROPPED ----------


def test_summarizer_called_once_per_rotation_with_all_dropped_messages():
    calls: list[list[dict]] = []

    def summarize(dropped: list[dict]) -> str:
        calls.append(list(dropped))
        return f"SUMMARY({len(dropped)})"

    cw = ContextWindow(
        max_tokens=25,
        strategy=Strategy.SUMMARIZE_DROPPED,
        token_counter=lambda m: 10,
        summarizer=summarize,
    )
    cw.add(_msg("system", "S"))
    # batch enough messages in one rotation that multiple need to drop
    cw.extend([_msg("user", f"U{i}") for i in range(5)])

    # one rotation -> one summarizer call -> all dropped in that pass
    assert len(calls) == 1
    assert len(calls[0]) >= 2  # multiple messages dropped together
    # the summary message is in the window
    contents = [m["content"] for m in cw.snapshot()]
    assert any(c.startswith("SUMMARY(") for c in contents)


def test_snapshot_does_not_leak_internal_summary_marker():
    # The synthetic summary message must look like a plain
    # {"role": "system", "content": ...} dict to callers: the private
    # bookkeeping key must never reach a snapshot handed to the model.
    cw = ContextWindow(
        max_tokens=25,
        strategy=Strategy.SUMMARIZE_DROPPED,
        token_counter=lambda m: 10,
        summarizer=lambda dropped: "SUM",
    )
    cw.add(_msg("system", "S"))
    cw.extend([_msg("user", f"U{i}") for i in range(5)])

    snap = cw.snapshot()
    # the summary made it in...
    assert any(m["content"] == "SUM" for m in snap)
    # ...but every message exposes only caller-facing keys
    for m in snap:
        assert set(m).issubset({"role", "content"})


def test_snapshot_dicts_are_copies_not_internal_references():
    # Mutating a dict from a snapshot must not corrupt internal state.
    cw = ContextWindow(max_tokens=100)
    cw.add(_msg("user", "hello"))
    snap = cw.snapshot()
    snap[0]["content"] = "tampered"
    assert cw.snapshot()[0]["content"] == "hello"


def test_summary_is_prepended_once_not_stacked():
    summarize_count = {"n": 0}

    def summarize(dropped: list[dict]) -> str:
        summarize_count["n"] += 1
        return f"S{summarize_count['n']}"

    cw = ContextWindow(
        max_tokens=25,
        strategy=Strategy.SUMMARIZE_DROPPED,
        token_counter=lambda m: 10,
        summarizer=summarize,
    )
    cw.add(_msg("system", "SYS"))
    # drive several rotations
    for i in range(6):
        cw.add(_msg("user", f"U{i}"))

    contents = [m["content"] for m in cw.snapshot()]
    summary_msgs = [c for c in contents if c.startswith("S")]
    # filter to summarizer-generated outputs only (the kept system head "SYS" also starts with S)
    summarizer_outputs = [c for c in contents if c.startswith("S") and c != "SYS"]
    # all summarizer outputs are folded into a single message
    assert len(summarizer_outputs) <= 1
    # the kept system head remains
    assert "SYS" in summary_msgs


def test_summarizer_must_return_string():
    def bad_summarize(dropped: list[dict]) -> str:
        return 42  # type: ignore[return-value]

    cw = ContextWindow(
        max_tokens=10,
        strategy=Strategy.SUMMARIZE_DROPPED,
        token_counter=lambda m: 10,
        summarizer=bad_summarize,
    )
    cw.add(_msg("user", "X"))
    with pytest.raises(TypeError):
        cw.add(_msg("user", "Y"))


# ---------- on_rotate telemetry ----------


def test_on_rotate_fires_per_rotation_with_dropped_count_and_tokens():
    events: list[RotateEvent] = []

    cw = ContextWindow(
        max_tokens=25,
        strategy=Strategy.OLDEST_NON_SYSTEM,
        token_counter=lambda m: 10,
        on_rotate=events.append,
    )
    # batch the over-budget adds so we get a single rotation event
    cw.add(_msg("system", "S"))
    cw.extend([_msg("user", "U1"), _msg("assistant", "A1"), _msg("user", "U2")])

    assert len(events) == 1
    ev = events[0]
    assert isinstance(ev, RotateEvent)
    assert ev.dropped_count >= 1
    assert ev.dropped_token_total >= 10
    assert ev.strategy is Strategy.OLDEST_NON_SYSTEM

    # one more streaming add that busts the budget triggers another event
    cw.add(_msg("user", "U3"))
    assert len(events) == 2


def test_on_rotate_does_not_fire_when_within_budget():
    events: list[RotateEvent] = []
    cw = ContextWindow(
        max_tokens=100,
        token_counter=lambda m: 10,
        on_rotate=events.append,
    )
    cw.add(_msg("user", "hi"))
    cw.add(_msg("assistant", "hello"))
    assert events == []


# ---------- set_budget / clear ----------


def test_set_budget_triggers_re_rotation():
    cw = ContextWindow(
        max_tokens=100,
        strategy=Strategy.OLDEST_NON_SYSTEM,
        token_counter=lambda m: 10,
    )
    cw.add(_msg("system", "S"))
    for i in range(5):
        cw.add(_msg("user", f"U{i}"))
    assert len(cw) == 6
    cw.set_budget(20)
    # budget enforced after re-rotation
    assert cw.token_count() <= 20


def test_set_budget_rejects_negative():
    cw = ContextWindow(max_tokens=100)
    with pytest.raises(ValueError):
        cw.set_budget(-1)


def test_clear_empties_the_window_but_keeps_config():
    cw = ContextWindow(max_tokens=10, strategy=Strategy.OLDEST_NON_SYSTEM)
    cw.add(_msg("user", "hi"))
    cw.clear()
    assert cw.snapshot() == []
    assert cw.token_count() == 0
    assert cw.max_tokens == 10
    assert cw.strategy is Strategy.OLDEST_NON_SYSTEM


# ---------- edge cases ----------


def test_single_message_bigger_than_budget_still_kept_when_pinned():
    # OLDEST_NON_SYSTEM with only a pinned system message larger than budget:
    # nothing can be evicted, so the message stays.
    cw = ContextWindow(
        max_tokens=5,
        strategy=Strategy.OLDEST_NON_SYSTEM,
        token_counter=_by_4,
    )
    cw.add(_msg("system", "x" * 1000))  # 250 tokens
    snap = cw.snapshot()
    assert len(snap) == 1


def test_single_oversized_unpinned_message_gets_evicted_by_oldest_first():
    cw = ContextWindow(
        max_tokens=5,
        strategy=Strategy.OLDEST_FIRST,
        token_counter=_by_4,
    )
    cw.add(_msg("user", "x" * 1000))  # 250 tokens, way over budget
    assert cw.snapshot() == []


def test_extend_rotates_once_at_end():
    events: list[RotateEvent] = []
    cw = ContextWindow(
        max_tokens=25,
        strategy=Strategy.OLDEST_NON_SYSTEM,
        token_counter=lambda m: 10,
        on_rotate=events.append,
    )
    cw.add(_msg("system", "S"))
    cw.extend([_msg("user", f"U{i}") for i in range(5)])
    # one batched rotation, not 5 separate ones
    assert len(events) == 1
    assert cw.token_count() <= 25


def test_pinned_roles_property_is_immutable_view():
    cw = ContextWindow(max_tokens=10)
    pins = cw.pinned_roles
    # frozenset has no add()
    with pytest.raises(AttributeError):
        pins.add("user")  # type: ignore[attr-defined]
    assert "system" in cw.pinned_roles


def test_zero_budget_drops_everything_when_strategy_allows():
    cw = ContextWindow(
        max_tokens=0,
        strategy=Strategy.OLDEST_FIRST,
        token_counter=lambda m: 1,
    )
    cw.add(_msg("user", "anything"))
    assert cw.snapshot() == []


def test_token_count_matches_counter_after_rotation():
    cw = ContextWindow(
        max_tokens=30,
        strategy=Strategy.OLDEST_NON_SYSTEM,
        token_counter=lambda m: 10,
    )
    cw.add(_msg("system", "S"))
    for i in range(10):
        cw.add(_msg("user", f"U{i}"))
    snap = cw.snapshot()
    summed = sum(10 for _ in snap)
    assert cw.token_count() == summed
    assert summed <= 30


def test_keep_last_n_negative_rejected():
    with pytest.raises(ValueError):
        ContextWindow(
            max_tokens=10,
            strategy=Strategy.KEEP_FIRST_AND_LAST_N,
            keep_last_n=-1,
        )


def test_non_string_content_counted_via_repr_fallback():
    # default counter handles non-string content without crashing
    cw = ContextWindow(max_tokens=1000)
    cw.add({"role": "tool", "content": [{"type": "image", "url": "..."}]})
    assert cw.token_count() >= 0
