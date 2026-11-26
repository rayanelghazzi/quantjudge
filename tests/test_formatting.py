import pytest

from quantjudge.formatting import render, validate_conversation

ONE_TURN = [{"role": "user", "content": "How do I reverse a list?"}]
MULTI_TURN = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "Hello!"},
    {"role": "user", "content": "How do I reverse a list?"},
]


class EchoTokenizer:
    """Stand-in tokenizer: records its arguments and joins messages simply."""

    def __init__(self) -> None:
        self.kwargs: dict = {}

    def apply_chat_template(self, conversation, **kwargs):
        self.kwargs = kwargs
        return "".join(f"[{m['role']}]{m['content']}\n" for m in conversation) + "\n\n"


def test_render_appends_answer_as_assistant_and_strips_trailing_whitespace():
    tok = EchoTokenizer()
    text = render(ONE_TURN, "Use items[::-1].", tok)
    assert text == "[user]How do I reverse a list?\n[assistant]Use items[::-1]."
    assert tok.kwargs == {
        "tokenize": False,
        "add_generation_prompt": False,
        "enable_thinking": False,
    }


def test_render_accepts_numpy_arrays_as_read_from_parquet():
    import numpy as np

    conversation = np.array(MULTI_TURN, dtype=object)
    assert render(conversation, "a", EchoTokenizer()) == render(MULTI_TURN, "a", EchoTokenizer())


def test_render_does_not_modify_the_input_conversation():
    conversation = [dict(m) for m in MULTI_TURN]
    render(conversation, "answer", EchoTokenizer())
    assert conversation == MULTI_TURN


@pytest.mark.parametrize(
    ("conversation", "message"),
    [
        ([], "empty"),
        ([{"role": "user"}], "'role' and 'content'"),
        ([{"role": "robot", "content": "x"}], "unknown role"),
        ([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], "end with"),
    ],
)
def test_validate_conversation_rejects_bad_input(conversation, message):
    with pytest.raises(ValueError, match=message):
        validate_conversation(conversation)


@pytest.fixture(scope="module")
def qwen3_tokenizer():
    transformers = pytest.importorskip("transformers")
    return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")


@pytest.mark.network
def test_render_with_qwen3_template(qwen3_tokenizer):
    text = render(ONE_TURN, "Use items[::-1].", qwen3_tokenizer)
    assert text == (
        "<|im_start|>user\nHow do I reverse a list?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\nUse items[::-1].<|im_end|>"
    )
    # Ends with the end-of-sequence token, so trainers do not append a second one.
    assert text.endswith(qwen3_tokenizer.eos_token)


@pytest.mark.network
def test_render_with_qwen3_template_keeps_earlier_turns(qwen3_tokenizer):
    text = render(MULTI_TURN, "Use items[::-1].", qwen3_tokenizer)
    assert text.startswith(
        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>"
    )
    assert text.count("<|im_start|>") == 4
