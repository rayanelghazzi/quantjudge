"""The one function that turns a conversation plus an answer into the text the judge reads.

Training, evaluation and serving must all call `render`. If two code paths formatted the same
input differently, the judge would silently score a different input at serving time than it
was trained on. Phase 3 checks that TRL and vLLM tokenize `render`'s output identically.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

Message = dict[str, str]


class ChatTokenizer(Protocol):
    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> Any: ...


def validate_conversation(conversation: Sequence[Message]) -> None:
    # len() rather than truthiness: conversations read from Parquet arrive as numpy arrays.
    if len(conversation) == 0:
        raise ValueError("conversation is empty")
    for i, message in enumerate(conversation):
        if set(message) < {"role", "content"}:
            raise ValueError(f"message {i} needs 'role' and 'content'")
        if message["role"] not in {"system", "user", "assistant"}:
            raise ValueError(f"message {i} has unknown role {message['role']!r}")
    if conversation[-1]["role"] != "user":
        raise ValueError("conversation must end with a user message")


def render(conversation: Sequence[Message], answer: str, tokenizer: ChatTokenizer) -> str:
    """Return the judge input: the conversation followed by `answer` as the assistant's reply.

    Uses the judge tokenizer's chat template with thinking disabled, and strips trailing
    whitespace so the text ends with the template's end-of-turn token. Trainers that append an
    end-of-sequence token only when it is missing then leave the text unchanged.
    """
    validate_conversation(conversation)
    messages = [{"role": m["role"], "content": m["content"]} for m in conversation]
    messages.append({"role": "assistant", "content": answer})
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    return text.rstrip()
