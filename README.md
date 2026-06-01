<p align="center">
  <img src="assets/banner.svg" alt="context-budget" width="900"/>
</p>

<p align="center">
  <a href="https://pypi.org/project/context-budget/"><img src="https://img.shields.io/pypi/v/context-budget?color=3b82f6&style=flat-square" alt="PyPI version"/></a>
  <a href="https://pypi.org/project/context-budget/"><img src="https://img.shields.io/pypi/pyversions/context-budget?color=06b6d4&style=flat-square" alt="Python versions"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-3b82f6?style=flat-square" alt="MIT License"/></a>
  <img src="https://img.shields.io/badge/dependencies-zero-06b6d4?style=flat-square" alt="Zero dependencies"/>
  <img src="https://img.shields.io/badge/status-beta-3b82f6?style=flat-square" alt="Beta"/>
</p>

<p align="center">
  <strong>Drop-in context window manager for Anthropic Claude and OpenAI.</strong><br/>
  Watches conversation size, automatically summarizes old turns, prunes tool outputs, and archives low-value messages — before you hit the limit.
</p>

---

## The Problem

Every LLM has a hard context limit. Long conversations, verbose tool outputs, and repeated content erode your usable budget fast. When you hit the ceiling you get an error — or worse, silently truncated context.

**context-budget** solves this transparently:

- Estimates token usage without an API call (4-chars-per-token heuristic)
- Summarizes old turns into a compact system message
- Truncates tool outputs and long assistant turns beyond configurable limits
- Preserves the most recent N messages intact
- Zero dependencies — no OpenAI or Anthropic SDK required

---

## Quick Start

```bash
pip install context-budget
```

```python
from context_budget import ContextBudget

budget = ContextBudget(max_tokens=200_000)  # Claude 3.5 limit

messages = [...]  # your conversation history

# Ensure it fits before sending to the API
messages = budget.fit(messages)

# Check stats at any time
print(budget.stats(messages))
# {'estimated_tokens': 14200, 'budget': 195904, 'usage_pct': 7.2, 'fits': True, 'message_count': 24}
```

### With callbacks

```python
budget = ContextBudget(
    max_tokens=200_000,
    on_prune=lambda removed: print(f"Pruned ~{removed} tokens"),
    on_summarize=lambda removed: print(f"Summarized ~{removed} tokens"),
)
```

---

## API Reference

### `ContextBudget`

The main entry point. Manages the full fit/summarize/prune pipeline.

```python
from context_budget import ContextBudget, Pruner, Summarizer

budget = ContextBudget(
    max_tokens=200_000,       # total context window size
    reserve_tokens=4_096,     # reserved for model output (subtracted from budget)
    summarize_threshold=0.8,  # trigger summarization when usage exceeds 80%
    pruner=Pruner(),          # see Pruner below
    summarizer=Summarizer(),  # see Summarizer below
    on_prune=None,            # optional callback: fn(tokens_removed: int)
    on_summarize=None,        # optional callback: fn(tokens_removed: int)
)
```

| Method | Returns | Description |
|--------|---------|-------------|
| `budget.fit(messages)` | `list[dict]` | Returns messages trimmed to fit the budget |
| `budget.fits(messages)` | `bool` | True if messages already fit |
| `budget.usage(messages)` | `float` | Fraction of budget used (e.g. `0.72` = 72%) |
| `budget.stats(messages)` | `dict` | Detailed usage stats |
| `budget.budget` | `int` | `max_tokens - reserve_tokens` |

**`fit()` strategy (in order):**
1. Return immediately if already fits
2. Summarize old turns if `usage >= summarize_threshold`
3. Prune tool outputs and long assistant messages
4. Return (hard-truncation by role is left to subclasses)

---

### `Pruner`

Truncates tool outputs and verbose assistant messages to reduce token count.

```python
from context_budget import Pruner

pruner = Pruner(
    max_tool_output_tokens=500,   # truncate tool/function results longer than this
    max_assistant_tokens=2000,    # truncate long assistant turns
    keep_last_n=6,                # always preserve last N messages intact
)
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `max_tool_output_tokens` | `500` | Max tokens for tool result messages |
| `max_assistant_tokens` | `2000` | Max tokens per assistant turn (older turns) |
| `keep_last_n` | `6` | Number of most-recent messages never touched |

System messages are always preserved regardless of `keep_last_n`.

---

### `Summarizer`

Collapses old conversation turns into a compact system message.

```python
from context_budget import Summarizer

summarizer = Summarizer(
    keep_recent_turns=10,                         # preserve last N user/assistant turns
    enabled=True,
    summary_label="[Summary of earlier conversation]",
)
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `keep_recent_turns` | `10` | Recent turns to keep verbatim |
| `enabled` | `True` | Set `False` to disable summarization entirely |
| `summary_label` | `"[Summary of earlier conversation]"` | Prefix for the summary system message |

By default, `_build_summary()` produces a structured plain-text summary without calling an LLM. Override it to use Claude/GPT for higher-quality summarization.

---

## LLM-Based Summarization

Subclass `Summarizer` and override `_build_summary()` to call your preferred model:

```python
import anthropic
from context_budget import Summarizer, ContextBudget

class ClaudeSummarizer(Summarizer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._client = anthropic.Anthropic()

    def _build_summary(self, messages: list[dict]) -> str:
        prompt = "Summarize this conversation concisely:\n\n" + "\n".join(
            f"{m['role']}: {m.get('content', '')[:500]}" for m in messages
        )
        response = self._client.messages.create(
            model="claude-3-haiku-20240307",
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text


budget = ContextBudget(
    max_tokens=200_000,
    summarizer=ClaudeSummarizer(keep_recent_turns=8),
)
```

---

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

All 16 tests cover `ContextBudget`, `Pruner`, and `Summarizer` edge cases including empty inputs, callbacks, system message preservation, and oversized content.

---

## License

MIT — see [LICENSE](LICENSE).
