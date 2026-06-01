from context_budget.pruner import Pruner


def test_prune_truncates_long_assistant():
    p = Pruner(max_assistant_tokens=10, keep_last_n=0)
    msgs = [{"role": "assistant", "content": "x" * 500}]
    result = p.prune(msgs, target_tokens=1000)
    assert "[pruned]" in result[0]["content"]
    assert len(result[0]["content"]) < 500


def test_prune_preserves_last_n():
    p = Pruner(max_assistant_tokens=5, keep_last_n=2)
    msgs = [
        {"role": "assistant", "content": "x" * 500},
        {"role": "user", "content": "last1"},
        {"role": "assistant", "content": "last2"},
    ]
    result = p.prune(msgs, target_tokens=100)
    assert result[-1]["content"] == "last2"
    assert result[-2]["content"] == "last1"


def test_prune_preserves_system():
    p = Pruner(keep_last_n=0)
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "x" * 1000},
    ]
    result = p.prune(msgs, target_tokens=100)
    assert result[0]["role"] == "system"
    assert result[0]["content"] == "sys"


def test_prune_empty_messages():
    p = Pruner()
    assert p.prune([], 1000) == []
