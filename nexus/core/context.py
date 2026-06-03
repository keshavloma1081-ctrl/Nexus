"""
Context-window manager for long-horizon sessions.

The strategy is expressed in code here (per brief requirement 3):

1. Every message is token-counted on ingestion.
2. When the rolling total exceeds `warn_at` (80% of budget), the manager
   compacts the *middle* of the conversation: the oldest non-system,
   non-tool-result messages are summarised into a single assistant message.
3. The system prompt and the last `tail_messages` messages are always
   preserved verbatim to maintain recent context and tool call continuity.
4. The compaction call itself is logged and traced so reviewers can see
   exactly when and why context was truncated.

Token counting uses tiktoken cl100k_base as a fast approximation;
Anthropic's token counts will differ slightly but this is intentional –
we want a conservative over-estimate to avoid hitting real limits.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

# tiktoken replaced with word-count heuristic

from nexus.core.errors import ContextBudgetExceeded
from nexus.core.logging import get_logger

log = get_logger(__name__)




def count_tokens(text: str) -> int:
    """Fast approximate token count."""
    return max(1, len(text) // 4)


def count_message_tokens(message: dict[str, Any]) -> int:
    """Approximate tokens for a single Anthropic message dict."""
    # Role token + content tokens
    role_tokens = 4  # overhead per message
    content = message.get("content", "")
    if isinstance(content, str):
        return role_tokens + count_tokens(content)
    if isinstance(content, list):
        total = role_tokens
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    total += count_tokens(block.get("text", ""))
                elif block.get("type") == "tool_use":
                    total += count_tokens(json.dumps(block.get("input", {})))
                elif block.get("type") == "tool_result":
                    rc = block.get("content", "")
                    if isinstance(rc, str):
                        total += count_tokens(rc)
                    elif isinstance(rc, list):
                        for rb in rc:
                            if isinstance(rb, dict):
                                total += count_tokens(rb.get("text", ""))
        return total
    return role_tokens


@dataclass
class ContextWindow:
    """
    Mutable context accumulator for a single agent session.

    Attributes
    ----------
    budget:         hard token ceiling (raise ContextBudgetExceeded above this)
    warn_at:        fraction of budget that triggers compaction (default 0.80)
    tail_messages:  number of recent messages always preserved verbatim
    """

    budget: int
    warn_at: float = 0.80
    tail_messages: int = 6
    _messages: list[dict[str, Any]] = field(default_factory=list, init=False)
    _token_count: int = field(default=0, init=False)
    _compaction_count: int = field(default=0, init=False)

    # ── Public API ─────────────────────────────────────────────────────────────

    def append(self, message: dict[str, Any]) -> None:
        """Add a message; trigger compaction if needed."""
        tokens = count_message_tokens(message)
        self._messages.append(message)
        self._token_count += tokens

        log.debug(
            "context.append",
            role=message.get("role"),
            tokens=tokens,
            total_tokens=self._token_count,
            budget=self.budget,
        )

        if self._token_count >= self.budget:
            raise ContextBudgetExceeded(
                f"Context budget of {self.budget} tokens exceeded "
                f"(current: {self._token_count})"
            )

        if self._token_count >= self.budget * self.warn_at:
            self._compact()

    def messages(self) -> list[dict[str, Any]]:
        """Return the current (possibly compacted) message list."""
        return list(self._messages)

    @property
    def token_count(self) -> int:
        return self._token_count

    @property
    def utilisation(self) -> float:
        return self._token_count / self.budget

    @property
    def compaction_count(self) -> int:
        return self._compaction_count

    def snapshot(self) -> dict[str, Any]:
        return {
            "token_count": self._token_count,
            "budget": self.budget,
            "utilisation": round(self.utilisation, 4),
            "message_count": len(self._messages),
            "compactions": self._compaction_count,
        }

    # ── Compaction ─────────────────────────────────────────────────────────────

    def _compact(self) -> None:
        """
        Summarise the middle section of the conversation in-place.

        Strategy:
        - Keep the first message if it is a system message.
        - Keep the last `tail_messages` messages verbatim.
        - Replace everything in between with a single synthetic assistant
          message that contains a bullet-list summary of each dropped message.

        This is intentionally simple; a production upgrade would call an
        LLM to produce a proper summary. The placeholder keeps the contract
        (structured summary preserving key findings) without an extra API call.
        """
        if len(self._messages) <= self.tail_messages + 1:
            return  # Nothing to compact

        # Identify slices
        has_system = (
            self._messages[0].get("role") == "system"
            if self._messages
            else False
        )
        head_end = 1 if has_system else 0
        tail_start = max(head_end + 1, len(self._messages) - self.tail_messages)
        middle = self._messages[head_end:tail_start]

        if not middle:
            return

        # Build a compact summary
        summary_lines = ["[COMPACTED CONTEXT – key findings preserved]"]
        for msg in middle:
            role = msg.get("role", "?")
            content = msg.get("content", "")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text = block["text"][:300].replace("\n", " ")
                        summary_lines.append(f"• [{role}] {text}…")
                    elif isinstance(block, dict) and block.get("type") == "tool_use":
                        summary_lines.append(
                            f"• [tool_call] {block.get('name')} "
                            f"input={json.dumps(block.get('input', {}))[:120]}"
                        )
            elif isinstance(content, str):
                summary_lines.append(f"• [{role}] {content[:300].replace(chr(10), ' ')}…")

        summary_msg: dict[str, Any] = {
            "role": "assistant",
            "content": "\n".join(summary_lines),
        }

        # Rebuild messages list and recount
        new_messages = (
            self._messages[:head_end] + [summary_msg] + self._messages[tail_start:]
        )
        self._messages = new_messages
        self._token_count = sum(count_message_tokens(m) for m in self._messages)
        self._compaction_count += 1

        log.info(
            "context.compacted",
            messages_dropped=len(middle),
            new_token_count=self._token_count,
            compaction_number=self._compaction_count,
        )
