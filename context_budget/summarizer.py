"""Summarizer — collapses old conversation turns into a summary message."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Summarizer:
    keep_recent_turns: int = 10   # keep last N user/assistant turns, summarize the rest
    enabled: bool = True
    summary_label: str = "[Summary of earlier conversation]"

    def summarize(self, messages: list[dict]) -> list[dict]:
        """
        Collapse old turns into a single summary system message.

        Keeps system messages, summarizes middle turns, preserves recent turns.
        Does NOT call an LLM — produces a structured summary from message content.
        For LLM-based summarization, subclass and override _build_summary().
        """
        if not self.enabled:
            return messages

        system = [m for m in messages if m.get("role") == "system"]
        convo = [m for m in messages if m.get("role") != "system"]

        keep = self.keep_recent_turns * 2  # user + assistant per turn
        if len(convo) <= keep:
            return messages

        old = convo[:-keep]
        recent = convo[-keep:]

        summary_text = self._build_summary(old)
        summary_msg = {
            "role": "system",
            "content": f"{self.summary_label}\n{summary_text}",
        }

        return system + [summary_msg] + recent

    def _build_summary(self, messages: list[dict]) -> str:
        """Build a plain-text summary from old messages. Override for LLM-based summarization."""
        lines = [f"[{m['role']}]: {str(m.get('content',''))[:200]}" for m in messages]
        return f"Earlier conversation ({len(messages)} messages):\n" + "\n".join(lines[:20])
