import json

from kz_support_lora.train import build_dataset, completion_text, tokenize_example


class FakeTokenizer:
    eos_token = "<e>"

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["add_generation_prompt"] and kwargs["tools"]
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
USER = {"role": "user", "content": "x"}
TEXT = {"role": "assistant", "content": "Привет!"}


def test_completion_text():
    assert completion_text(CALL, "<e>") == (
        '<tool_call>\n{"name": "get_order_status", "arguments": {}}\n</tool_call><e>'
    )
    assert completion_text(TEXT, "<e>") == "Привет!<e>"


def test_labels_cover_only_the_answer():
    example = tokenize_example(FakeTokenizer(), [USER, TEXT])
    prompt = 3  # system-less: 1 сообщение + 2
    assert example["labels"][:prompt] == [-100] * prompt
    answer = example["labels"][prompt:]
    assert "".join(map(chr, answer)) == "Привет!<e>"
    assert example["input_ids"][prompt:] == answer
    assert len(example["input_ids"]) == len(example["labels"])


def test_too_long_examples_are_dropped_not_truncated():
    rows = [
        {"messages": [USER, TEXT]},
        {"messages": [USER, {**TEXT, "content": "a" * 50}]},
    ]
    assert len(build_dataset(FakeTokenizer(), rows, max_length=20)) == 1
    json.dumps(build_dataset(FakeTokenizer(), rows))
