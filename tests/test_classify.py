from quantjudge.classify import user_text


def test_user_text_joins_user_turns_only_oldest_first():
    conversation = [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "an answer"},
        {"role": "user", "content": "follow-up"},
    ]
    assert user_text(conversation) == "first question\nfollow-up"


def test_user_text_is_truncated():
    assert len(user_text([{"role": "user", "content": "x" * 10_000}], max_chars=100)) == 100
