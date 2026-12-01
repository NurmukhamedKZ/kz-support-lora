import json

from kz_support_lora.synthetic import SIZE, collect, export


def test_export_and_import(tmp_path):
    export(tmp_path)
    prompts = sorted(tmp_path.glob("prompt_*.txt"))
    assert len(prompts) == 12
    text = prompts[0].read_text(encoding="utf-8")
    # модель, пишущая тест, не должна видеть правильный вызов
    assert "calculate_quote" not in text and '"gold"' not in text

    card = json.loads((tmp_path / "cards.jsonl").read_text().splitlines()[0])
    word = {"ru": "привет", "latin": "salem", "kk_ru_letters": "салем"}
    answer = {
        card["id"]: {s["key"]: word.get(card["style"], "сәлем") for s in card["slots"]}
    }
    (tmp_path / "answer_01.json").write_text(
        f"```json\n{json.dumps(answer, ensure_ascii=False)}\n```", encoding="utf-8"
    )
    examples, found = collect(tmp_path)
    assert [e["id"] for e in examples] == [card["id"]]
    assert len(found) >= SIZE - 1

    answer[card["id"]] = dict.fromkeys(answer[card["id"]])
    (tmp_path / "answer_01.json").write_text(json.dumps(answer), encoding="utf-8")
    assert collect(tmp_path)[0] == []
