import json

from kz_support_lora.metrics import score
from kz_support_lora.parsing import parse
from kz_support_lora.tools import validate_call
from kz_support_lora.train_data import (
    build,
    card_problems,
    filter_train,
    generate_split,
    read_cards,
    similar_pairs,
    swapped_ids,
)

WORDS = {"ru": "привет", "latin": "salem", "kk_ru_letters": "салем"}
CLIENT = {*WORDS.values(), "сәлем қалай", "салем калай"}


def fake_teacher(cards):
    styles = {c["id"]: c["style"] for c in cards}

    def ask(system, body):
        answer: dict = {}
        for item in json.loads(body)["messages"]:
            word = WORDS.get(styles[item["card"]], "сәлем қалай")
            answer.setdefault(item["card"], {})[item["key"]] = word
        return {"raw": json.dumps(answer, ensure_ascii=False)}

    return ask


def test_generate_resume_and_build(tmp_path):
    cards = read_cards("train", tmp_path)
    assert len(cards) == 4000
    ask = fake_teacher(cards)
    assert generate_split("train", tmp_path, limit=60, ask=ask) == 0

    def forbidden(system, body):
        raise AssertionError("всё уже написано")

    assert generate_split("train", tmp_path, limit=60, ask=forbidden) == 0

    sizes = build(tmp_path)
    assert sizes == {"train": 60, "train_noswap": 60, "valid": 0}
    rows = [json.loads(x) for x in (tmp_path / "train.jsonl").read_text().splitlines()]
    plain = [
        json.loads(x)
        for x in (tmp_path / "train_noswap.jsonl").read_text().splitlines()
    ]
    gold = {c["id"]: c for c in cards}
    for row, same in zip(rows, plain, strict=True):
        card, target = gold[row["id"]], row["messages"][-1]
        assert target["role"] == "assistant"
        if card["gold"] is None:
            assert target["content"] and "tool_calls" not in target
        else:
            f = target["tool_calls"][0]["function"]
            arguments = json.loads(f["arguments"])
            assert validate_call(f["name"], arguments) == []
            # учим ровно тому, что метрика считает правильным
            call = {"name": f["name"], "arguments": arguments}
            raw = f"<tool_call>{json.dumps(call)}</tool_call>"
            assert score(card["gold"], parse(raw, "hermes"), card["files"])["exact"]
        written, original = (
            " ".join(m["content"] for m in r["messages"] if m["content"] in CLIENT)
            for r in (row, same)
        )
        if row["swapped"]:
            assert card["style"] in ("kk", "mixed")
            assert "салем калай" in written and "сәлем қалай" in original
        else:
            assert written == original
    assert any(row["swapped"] for row in rows)
    assert not any(row["swapped"] for row in plain)


def test_swap_half_of_kazakh_and_mixed(tmp_path):
    cards = read_cards("train", tmp_path)
    styles = [c["style"] for c in cards if c["id"] in swapped_ids(cards)]
    assert len(styles) == 800 and set(styles) == {"kk", "mixed"}


def test_bad_texts_are_requested_again(tmp_path):
    calls = []

    def empty(system, body):
        calls.append(body)
        return {"raw": "{}"}

    assert generate_split("train", tmp_path, limit=10, ask=empty) == 10
    assert len(calls) == 3


def test_mixed_script_word_is_rejected():
    card = {"id": "x", "style": "kk_ru_letters", "slots": [{"key": "m1", "task": "t"}]}
    card["gold"] = {"name": "get_price_list", "arguments": {}}
    assert card_problems(card, {"m1": "расимдей саlыныzшы"})
    assert not card_problems(card, {"m1": "PDF-ти жибердим, рахмет"})


def test_filter_train(tmp_path):
    def row(i, text, role="user"):
        return {"id": i, "messages": [{"role": role, "content": text}]}

    rows = [row(f"t{i}", "рахмет сау болыңыз") for i in range(8)]
    rows += [row("leak", "Салем, канша турады?"), row("own", "прайс жибер")]
    for name in ("train", "train_noswap"):
        (tmp_path / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
    test = tmp_path / "test.jsonl"
    test.write_text(json.dumps(row("x", "салем канша турады")) + "\n", encoding="utf-8")

    assert filter_train(tmp_path, test) == {"kept": 6, "removed": 4, "leaks": 1}
    kept = [
        json.loads(x)["id"] for x in (tmp_path / "train.jsonl").read_text().splitlines()
    ]
    assert kept == ["t0", "t1", "t2", "t3", "t4", "own"]
    assert "leak\tпохоже на тест" in (tmp_path / "removed.tsv").read_text()


def test_similar_pairs():
    def row(i, text):
        return {"id": i, "messages": [{"role": "user", "content": text}]}

    left = [row("a", "салем канша турады"), row("b", "Салем, канша турады?")]
    assert similar_pairs(left)[0][:3] == (100, "a", "b")
    assert similar_pairs(left, [row("c", "прайс жиберинизши")]) == []
