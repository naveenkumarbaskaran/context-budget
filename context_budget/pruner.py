"""Pruner — removes low-value content to reduce token count."""

from __future__ import annotations

from dataclasses import dataclass

CHARS_PER_TOKEN = 4.0


def _estimate(text: str) -> int:
    return max(1, int(len(text) / CHARS_PER_TOKEN))


@dataclass
class Pruner:
    max_tool_output_tokens: int = 500   # truncate tool results longer than this
    max_assistant_tokens: int = 2000    # truncate long assistant turns
    keep_last_n: int = 6                # always preserve last N messages intact

    def prune(self, messages: list[dict], target_tokens: int) -> list[dict]:
        """
        Reduce token count by truncating tool outputs and long assistant messages.
        Always preserves system messages and the last `keep_last_n` messages.
        """
        if not messages:
            return messages

        system = [m for m in messages if m.get("role") == "system"]
        convo = [m for m in messages if m.get("role") != "system"]

        if self.keep_last_n == 0:
            protected = []
            prunable = convo
        elif len(convo) > self.keep_last_n:
            protected = convo[-self.keep_last_n:]
            prunable = convo[:-self.keep_last_n]
        else:
            protected = convo
            prunable = []

        pruned = []
        for msg in prunable:
            pruned.append(self._prune_message(msg))

        result = system + pruned + protected
        return result

    def _prune_message(self, msg: dict) -> dict:
        role = msg.get("role", "")
        content = msg.get("content", "")

        if role == "tool" or (isinstance(content, str) and len(content) > self.max_tool_output_tokens * int(CHARS_PER_TOKEN)):
            if isinstance(content, str) and _estimate(content) > self.max_tool_output_tokens:
                limit = self.max_tool_output_tokens * int(CHARS_PER_TOKEN)
                return {**msg, "content": content[:limit] + " [pruned]"}

        if role == "assistant" and isinstance(content, str):
            if _estimate(content) > self.max_assistant_tokens:
                limit = self.max_assistant_tokens * int(CHARS_PER_TOKEN)
                return {**msg, "content": content[:limit] + " [pruned]"}

        return msg
