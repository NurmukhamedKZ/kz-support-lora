import json
import re
from collections import Counter
from datetime import date

import pytest

from kz_support_lora.cards import SITUATIONS, STYLES, generate, preview, render
from kz_support_lora.metrics import NO_CALL, score
from kz_support_lora.pricing import quote
from kz_support_lora.tools import validate_call

CARDS = generate(2000, seed=1)


def test_quote_by_hand():
    arguments = {
        "items": [
            {
                "kind": "pages",
                "source_lang": "en",
                "target_lang": "kk",
                "volume": 2,
                "complexity": "medium",
            }
        ],
        "urgency": "24h",
        "notary_count": 1,
    }
    # 2 * 3600 * 1.5 + 3000; пятница + 1 рабочий день = понедельник
    assert quote(arguments, date(2026, 12, 4)) == (13800, date(2026, 12, 7))


def test_shares_and_styles():
    assert Counter(c["class"] for c in CARDS) == {
        "calculate_quote": 600,
        "no_call": 400,
        "create_order": 300,
        "update_order": 240,
        "escalate_to_manager": 220,
        "get_order_status": 120,
        "get_price_list": 120,
    }
    assert Counter(c["style"] for c in CARDS) == dict.fromkeys(STYLES, 400)
    assert {c["situation"] for c in CARDS} == {
        s.__name__ for group in SITUATIONS.values() for s in group
    }


def test_gold_is_valid_and_scores_as_correct():
    for card in CARDS:
        gold = card["gold"]
        assert (gold["name"] if gold else NO_CALL) == card["class"]
        row = score(gold, [gold] if gold else [], card["files"])
        assert row["exact"], card["id"]
        assert row["valid"] is not False, (card["id"], gold)
        # необязательные поля эталона и номера файлов — не выдумки
        assert not row["invented"], card["id"]


def test_history_calls_are_valid():
    for card in CARDS:
        for message in card["messages"]:
            for call in message.get("tool_calls", []):
                function = call["function"]
                arguments = json.loads(function["arguments"])
                assert validate_call(function["name"], arguments) == [], card["id"]


def test_history_length_and_slots():
    for card in CARDS:
        users = [m["content"] for m in card["messages"] if m["role"] == "user"]
        assert len(users) <= 4, card["id"]  # до 3 в истории и новое
        assert all("{" + s["key"] + "}" in users for s in card["slots"])
        assert card["messages"][-1]["role"] == "user"


def test_order_rules():
    for card in CARDS:
        system = card["messages"][0]["content"].rsplit("\n\n", 1)[1]
        if card["class"] == "create_order":
            assert "статус draft" not in system
            assert "Последний расчёт: нет" not in system
            assert card["files"]
        if card["class"] == "update_order":
            assert "статус draft" in system


def test_deadline_not_before_ready_date():
    for card in CARDS:
        if card["situation"] == "create_with_deadline":
            system = card["messages"][0]["content"]
            ready = re.search(r"готовность (\d{4}-\d\d-\d\d)", system).group(1)
            assert card["gold"]["arguments"]["deadline"] >= ready, card["id"]


def test_render_and_preview():
    card = next(c for c in CARDS if len(c["slots"]) == 2)
    messages = render(card, {"m1": "салем", "m2": "канша турады"})
    assert messages[-1]["content"] == "канша турады"
    assert "{m1}" not in json.dumps(messages, ensure_ascii=False)
    assert "НАПИСАТЬ" in preview(card)


def test_same_seed_same_cards():
    assert generate(50, seed=7) == generate(50, seed=7)
    with pytest.raises(KeyError):
        render(CARDS[0], {})
