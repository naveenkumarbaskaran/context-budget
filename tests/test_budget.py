from context_budget.budget import ContextBudget
from context_budget.pruner import Pruner
from context_budget.summarizer import Summarizer


def _msgs(n: int, role_cycle=("user", "assistant")) -> list[dict]:
    return [{"role": role_cycle[i % len(role_cycle)], "content": f"message {i}"} for i in range(n)]


def _long_msg(role: str, chars: int) -> dict:
    return {"role": role, "content": "x" * chars}


def test_fits_returns_true_for_small_messages():
    b = ContextBudget(max_tokens=10_000)
    assert b.fits(_msgs(5))


def test_fit_passthrough_when_already_fits():
    b = ContextBudget(max_tokens=10_000)
    msgs = _msgs(3)
    assert b.fit(msgs) == msgs


def test_fit_reduces_oversized_messages():
    b = ContextBudget(max_tokens=500, reserve_tokens=0,
                      pruner=Pruner(max_assistant_tokens=10, keep_last_n=1),
                      summarizer=Summarizer(enabled=False))
    msgs = [_long_msg("assistant", 5000), {"role": "user", "content": "hi"}]
    result = b.fit(msgs)
    total = sum(len(m["content"]) for m in result if isinstance(m.get("content"), str))
    assert total < 5000 + len("hi")


def test_usage_below_1_for_small_messages():
    b = ContextBudget(max_tokens=10_000)
    assert b.usage(_msgs(5)) < 1.0


def test_usage_above_1_for_huge_messages():
    b = ContextBudget(max_tokens=100, reserve_tokens=0)
    msgs = [_long_msg("user", 5000)]
    assert b.usage(msgs) > 1.0


def test_stats_returns_expected_keys():
    b = ContextBudget(max_tokens=10_000)
    s = b.stats(_msgs(3))
    assert "estimated_tokens" in s
    assert "budget" in s
    assert "usage_pct" in s
    assert "fits" in s
    assert "message_count" in s


def test_on_prune_callback_fires():
    fired = []
    b = ContextBudget(
        max_tokens=200, reserve_tokens=0,
        pruner=Pruner(max_assistant_tokens=5, keep_last_n=1),
        summarizer=Summarizer(enabled=False),
        on_prune=lambda removed: fired.append(removed),
    )
    msgs = [_long_msg("assistant", 2000), {"role": "user", "content": "hi"}]
    b.fit(msgs)
    assert len(fired) >= 1


def test_system_messages_always_preserved():
    b = ContextBudget(max_tokens=500, reserve_tokens=0,
                      pruner=Pruner(keep_last_n=1),
                      summarizer=Summarizer(enabled=False))
    msgs = [{"role": "system", "content": "important system"}] + [_long_msg("assistant", 3000)]
    result = b.fit(msgs)
    assert any(m["role"] == "system" and "important system" in m["content"] for m in result)
