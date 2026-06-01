from context_budget.summarizer import Summarizer


def _turns(n):
    msgs = []
    for i in range(n):
        msgs.append({"role": "user", "content": f"user {i}"})
        msgs.append({"role": "assistant", "content": f"assistant {i}"})
    return msgs


def test_summarize_collapses_old_turns():
    s = Summarizer(keep_recent_turns=2)
    msgs = _turns(10)  # 20 messages
    result = s.summarize(msgs)
    # should have: summary system msg + 4 recent messages (2 turns)
    assert len(result) < len(msgs)
    assert any("[Summary" in m.get("content", "") for m in result if m["role"] == "system")


def test_summarize_preserves_recent_turns():
    s = Summarizer(keep_recent_turns=2)
    msgs = _turns(10)
    result = s.summarize(msgs)
    recent = [m for m in result if m["role"] != "system"]
    assert recent[-1]["content"] == "assistant 9"
    assert recent[-2]["content"] == "user 9"


def test_summarize_no_op_when_under_limit():
    s = Summarizer(keep_recent_turns=20)
    msgs = _turns(5)
    result = s.summarize(msgs)
    assert result == msgs


def test_summarize_disabled():
    s = Summarizer(enabled=False)
    msgs = _turns(10)
    result = s.summarize(msgs)
    assert result == msgs


def test_system_messages_preserved():
    s = Summarizer(keep_recent_turns=2)
    msgs = [{"role": "system", "content": "sys"}] + _turns(10)
    result = s.summarize(msgs)
    assert result[0]["role"] == "system"
    assert result[0]["content"] == "sys"
