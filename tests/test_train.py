import json

from kz_support_lora.infer import COMPACT_HEADER, compact_messages
from kz_support_lora.train import (
    build_dataset,
    completion_text,
    pad_batch,
    tokenize_example,
)


class FakeTokenizer:
    eos_token = "<e>"

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["add_generation_prompt"] and kwargs["tools"] is None
        return {"input_ids": [1] * (len(messages) + 2)}

    def __call__(self, text, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": [ord(c) for c in text]}


CALL = {
    "role": "assistant",
    "content": "",
    "tool_calls": [
        {
            "id": "c",
            "type": "function",
            "function": {"name": "get_order_status", "arguments": "{}"},
        }
    ],
}
SYSTEM = {
    "role": "system",
    "content": "Правила…\n\nПрайс…\n\nСегодня: 2026-12-01.\nФайлов нет",
}
USER = {"role": "user", "content": "x"}
TEXT = {"role": "assistant", "content": "Привет!"}


def test_completion_text():
    assert completion_text(CALL, "<e>") == (
        '<tool_call>\n{"name": "get_order_status", "arguments": {}}\n</tool_call><e>'
    )
    assert completion_text(TEXT, "<e>") == "Привет!<e>"


def test_compact_messages_keep_only_context():
    result = compact_messages([SYSTEM, USER])
    assert result[0]["content"] == f"{COMPACT_HEADER}\nСегодня: 2026-12-01.\nФайлов нет"
    assert "Правила" not in result[0]["content"] and "Прайс" not in result[0]["content"]
    assert result[1:] == [USER]


def test_labels_cover_only_the_answer():
    example = tokenize_example(FakeTokenizer(), [SYSTEM, USER, TEXT])
    prompt = 4  # 2 сообщения + 2
    assert example["labels"][:prompt] == [-100] * prompt
    answer = example["labels"][prompt:]
    assert "".join(map(chr, answer)) == "Привет!<e>"
    assert example["input_ids"][prompt:] == answer
    assert len(example["input_ids"]) == len(example["labels"])


def test_too_long_examples_are_dropped_not_truncated():
    rows = [
        {"messages": [SYSTEM, USER, TEXT]},
        {"messages": [SYSTEM, USER, {**TEXT, "content": "a" * 50}]},
    ]
    assert len(build_dataset(FakeTokenizer(), rows, max_length=20)) == 1
    json.dumps(build_dataset(FakeTokenizer(), rows))


def test_pad_batch_masks_padding():
    batch = [
        {"input_ids": [5, 6, 7], "labels": [-100, 6, 7]},
        {"input_ids": [8], "labels": [8]},
    ]
    out = pad_batch(batch, pad_id=0)
    assert out["input_ids"] == [[5, 6, 7], [8, 0, 0]]
    assert out["labels"] == [[-100, 6, 7], [8, -100, -100]]
    assert out["attention_mask"] == [[1, 1, 1], [1, 0, 0]]
