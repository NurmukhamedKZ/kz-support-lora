import json
from pathlib import Path

import pytest

from kz_support_lora.cards import generate, render
from kz_support_lora.evaluate import evaluate, table
from kz_support_lora.infer import (
    FEWSHOT_PATH,
    claude_command,
    fewshot_block,
    read_jsonl,
    run,
)
from kz_support_lora.metrics import CLASSES, NO_CALL, score
from kz_support_lora.parsing import parse

CALL = '{"name": "get_price_list", "arguments": {}}'
PRICE = {"name": "get_price_list", "arguments": {}}


@pytest.mark.parametrize(
    ("raw", "fmt", "expected"),
    [
        (f"<tool_call>\n{CALL}\n</tool_call>", "hermes", [PRICE]),
        (f"<think>\n\n</think>\n<tool_call>{CALL}", "hermes", [PRICE]),
        (f"<tool_call>{CALL}</tool_call>\n" * 2, "hermes", [PRICE, PRICE]),
        ("Пришлите файл.", "hermes", []),
        (
            '<|python_tag|>{"name": "get_price_list", "parameters": {}}',
            "llama",
            [PRICE],
        ),
        (f"{CALL}; {CALL}", "llama", [PRICE, PRICE]),
        (f"```json\n{CALL}\n```", "claude", [PRICE]),
        (f"Сейчас покажу.\n{CALL}", "claude", [PRICE]),
        ("Стоимость {total} назову позже.", "claude", []),
    ],
)
def test_parse(raw, fmt, expected):
    assert parse(raw, fmt) == expected


@pytest.mark.parametrize(
    ("raw", "fmt"),
    [
        ('<tool_call>{"name": "calculate_quote", "arguments": {', "hermes"),
        (CALL, "hermes"),  # без тегов
        ('<tool_call>["x"]</tool_call>', "hermes"),
        ('{"name": "calculate_quote", "arguments": {', "claude"),
        ('{"tool": "get_price_list"}', "llama"),
    ],
)
def test_broken_call_is_not_text(raw, fmt):
    row = score(None, parse(raw, fmt), [])
    assert row["pred"] != NO_CALL
    assert row["valid"] is False


def test_fewshot_examples_cover_classes_and_are_correct():
    examples = json.loads(FEWSHOT_PATH.read_text(encoding="utf-8"))
    assert {e["gold"]["name"] if e["gold"] else NO_CALL for e in examples} == set(
        CLASSES
    )
    for e in examples:
        row = score(e["gold"], [e["gold"]] if e["gold"] else [], e["files"])
        assert row["exact"] and row["valid"] is not False
    block = fewshot_block(examples)
    assert "{m1}" not in block and block.count("Правильный ответ") == 7


def test_claude_is_isolated():
    command = claude_command("x")
    assert "--safe-mode" in command
    assert command[command.index("--tools") + 1] == ""


def _examples():
    result = []
    for card in generate(10, seed=3):
        texts = {s["key"]: "салем" for s in card["slots"]}
        result.append({**card, "messages": render(card, texts)})
    return result


def test_run_resumes_and_evaluate(tmp_path: Path):
    examples, out = _examples(), tmp_path / "out.jsonl"
    tag = {"model": "m", "format": "hermes"}
    calls = []

    def fake(messages):
        calls.append(messages)
        return {"raw": "Пришлите файл."}

    run(examples[:4], out, fake, tag)
    with out.open("a") as f:
        f.write('{"id": "обры')
    run(examples, out, fake, tag)
    assert len(calls) == 10
    assert len(read_jsonl(out)) == 10

    with pytest.raises(SystemExit):
        run(examples, out, fake, {**tag, "model": "другая"})
    with pytest.raises(SystemExit):
        evaluate(examples, read_jsonl(out)[:5])

    result = evaluate(examples, read_jsonl(out), resamples=10)
    expected = sum(e["gold"] is None for e in examples) / 10
    assert result["all"]["metrics"]["exact_match"] == expected
    assert "| all | 10 | 0 |" in table(result)
