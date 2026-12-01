import csv

import pytest

from kz_support_lora.cards import STYLES
from kz_support_lora.collect import WRITERS, collect, export, problems


def test_export_fill_import(tmp_path):
    export(tmp_path)
    with pytest.raises(SystemExit):
        export(tmp_path)

    examples, found = collect(tmp_path)
    assert len(found) >= 200  # всё пусто
    assert not examples

    # заполняем только первую карточку первого автора
    path = tmp_path / "me.csv"
    with open(path, encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    assert all(">>> ЭТО СООБЩЕНИЕ <<<" in row["context"] for row in data)
    assert "calculate_quote" not in "".join(row["context"] for row in data)
    first = data[0]["card"]
    filled = {STYLES["latin"]: "salem", STYLES["ru"]: "привет"}
    filled[STYLES["kk_ru_letters"]] = "салем"
    for row in data:
        if row["card"] == first:
            row["text"] = filled.get(row["style"], "сәлем")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, data[0].keys())
        out.writeheader()
        out.writerows(data)
    examples, _ = collect(tmp_path)
    assert [e["id"] for e in examples] == [first]
    assert examples[0]["writer"] == "me"
    assert "{m1}" not in str(examples[0]["messages"])
    assert sum(WRITERS.values()) == 200


@pytest.mark.parametrize(
    ("style", "text", "ok"),
    [
        ("kk", "Сәлем, бағасы қанша?", True),
        ("kk", "Салем, канша турады?", False),
        ("kk_ru_letters", "Салем, канша турады?", True),
        ("kk_ru_letters", "Сәлем", False),
        ("latin", "salem, kansha turady?", True),
        ("latin", "салем", False),
        ("ru", "Сколько стоит?", True),
        ("mixed", "Сәлем, сколько стоит?", True),
        ("ru", "Попроси прислать прайс (список цен)", False),
        ("ru", "  ", False),
    ],
)
def test_problems(style, text, ok):
    card = {
        "id": "live-0001",
        "style": style,
        "slots": [{"key": "m1", "task": "Попроси прислать прайс (список цен)."}],
    }
    assert (problems(card, {"m1": text}) == []) is ok
