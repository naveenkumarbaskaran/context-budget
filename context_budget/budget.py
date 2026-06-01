"""ContextBudget — main entry point for context window management."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from context_budget.pruner import Pruner
from context_budget.summarizer import Summarizer


CHARS_PER_TOKEN = 4.0


def _estimate_tokens(messages: list[dict]) -> int:
    total = 0
    for m in messages:
        content = m.get("content", "")
        if isinstance(content, str):
            total += max(1, int(len(content) / CHARS_PER_TOKEN))
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    total += max(1, int(len(block.get("text", "")) / CHARS_PER_TOKEN))
    return total


@dataclass
class ContextBudget:
    """
    Automatic context window manager.

    Wraps a list of messages and ensures they fit within the token budget
    by pruning, archiving, and optionally summarizing old turns.

    Usage:
        budget = ContextBudget(max_tokens=100_000)
        messages = budget.fit(messages)
        # messages now fits within 100k tokens
    """

    max_tokens: int = 100_000
    reserve_tokens: int = 4_096       # reserved for model output
    summarize_threshold: float = 0.8  # summarize when usage > 80%
    pruner: Pruner = field(default_factory=Pruner)
    summarizer: Summarizer = field(default_factory=Summarizer)
    on_prune: Callable[[int], None] | None = None   # callback(tokens_removed)
    on_summarize: Callable[[int], None] | None = None

    @property
    def budget(self) -> int:
        return self.max_tokens - self.reserve_tokens

    def usage(self, messages: list[dict]) -> float:
        """Return fraction of budget used (0.0–1.0+)."""
        return _estimate_tokens(messages) / self.budget

    def fits(self, messages: list[dict]) -> bool:
        return _estimate_tokens(messages) <= self.budget

    def fit(self, messages: list[dict]) -> list[dict]:
        """
        Return a version of messages that fits within the budget.

        Strategy:
          1. If already fits → return as-is
          2. If usage > summarize_threshold → summarize oldest turns
          3. Prune tool outputs and long assistant messages
          4. Hard-truncate history as last resort
        """
        if self.fits(messages):
            return messages

        # Step 1: summarize if above threshold
        if self.usage(messages) >= self.summarize_threshold and self.summarizer.enabled:
            before = _estimate_tokens(messages)
            messages = self.summarizer.summarize(messages)
            removed = before - _estimate_tokens(messages)
            if self.on_summarize and removed > 0:
                self.on_summarize(removed)

        if self.fits(messages):
            return messages

        # Step 2: prune tool outputs and verbose assistant messages
        before = _estimate_tokens(messages)
        messages = self.pruner.prune(messages, target_tokens=self.budget)
        removed = before - _estimate_tokens(messages)
        if self.on_prune and removed > 0:
            self.on_prune(removed)

        return messages

    def stats(self, messages: list[dict]) -> dict:
        tokens = _estimate_tokens(messages)
        return {
            "estimated_tokens": tokens,
            "budget": self.budget,
            "usage_pct": round(tokens / self.budget * 100, 1),
            "fits": tokens <= self.budget,
            "message_count": len(messages),
        }
