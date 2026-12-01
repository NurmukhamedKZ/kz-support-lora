import pytest
from jsonschema import Draft202012Validator

from kz_support_lora.tools import TOOL_NAMES, TOOLS, validate_call

PAGES = {
    "kind": "pages",
    "source_lang": "kk",
    "target_lang": "en",
    "volume": 2,
    "complexity": "simple",
}
DOCUMENT = {
    "kind": "document",
    "document": "passport",
    "count": 1,
    "source_lang": "ru",
    "target_lang": "en",
}
ORDER = {
    "title": "Перевод диплома",
    "source_lang": "kk",
    "target_lang": "en",
    "file_indexes": [1],
    "brief": "",
}


def test_six_prod_tools():
    assert sorted(TOOL_NAMES) == sorted(
        [
            "calculate_quote",
            "get_price_list",
            "create_order",
            "update_order",
            "get_order_status",
            "escalate_to_manager",
        ]
    )


@pytest.mark.parametrize("tool", TOOLS, ids=TOOL_NAMES)
def test_schema_is_valid_openai_tool(tool):
    assert tool["type"] == "function"
    assert tool["function"]["description"]
    Draft202012Validator.check_schema(tool["function"]["parameters"])


VALID = [
    ("calculate_quote", {"items": [PAGES], "notary_count": 1}),
    (
        "calculate_quote",
        {
            "items": [DOCUMENT, PAGES],
            "urgency": "24h",
            "apostille_count": 1,
            "poor_scan": True,
        },
    ),
    ("get_price_list", {}),
    ("create_order", ORDER),
    (
        "create_order",
        {
            **ORDER,
            "file_indexes": [1, 2],
            "deadline": "2026-12-05",
            "volume": 2,
            "volume_unit": "pages",
            "client_name": "Айгерим",
        },
    ),
    ("update_order", {"deadline": "2026-12-05"}),
    ("update_order", {"volume": 5, "volume_unit": "pages"}),
    ("get_order_status", {}),
    ("escalate_to_manager", {"reason": "discount_request"}),
]


@pytest.mark.parametrize(("name", "arguments"), VALID)
def test_valid_calls(name, arguments):
    assert validate_call(name, arguments) == []


INVALID = [
    ("calculate_quote", {"items": []}, "нет позиций"),
    ("calculate_quote", {}, "нет items"),
    (
        "calculate_quote",
        {"items": [{**PAGES, "source_lang": "kazakh"}]},
        "язык словом, а не кодом",
    ),
    (
        "calculate_quote",
        {"items": [{**PAGES, "complexity": "hard"}]},
        "неизвестная сложность",
    ),
    ("calculate_quote", {"items": [{**PAGES, "volume": 1.5}]}, "дробные страницы"),
    ("calculate_quote", {"items": [{**PAGES, "volume": 0}]}, "ноль страниц"),
    (
        "calculate_quote",
        {"items": [{**DOCUMENT, "document": "Паспорт"}]},
        "документ не из enum",
    ),
    (
        "calculate_quote",
        {"items": [{**DOCUMENT, "direction": "С русского на английский"}]},
        "direction из прода",
    ),
    (
        "calculate_quote",
        {"items": [{**PAGES, "kind": "document"}]},
        "kind не совпадает с полями",
    ),
    (
        "calculate_quote",
        {"items": [PAGES], "urgency": "urgent"},
        "неизвестная срочность",
    ),
    (
        "calculate_quote",
        {"items": [PAGES], "notary_count": -1},
        "отрицательное заверение",
    ),
    ("calculate_quote", {"items": [PAGES], "price": 5000}, "выдуманный аргумент"),
    ("get_price_list", {"document": "passport"}, "у прайса нет аргументов"),
    (
        "create_order",
        {k: v for k, v in ORDER.items() if k != "file_indexes"},
        "без файлов",
    ),
    ("create_order", {**ORDER, "file_indexes": []}, "пустой список файлов"),
    ("create_order", {**ORDER, "file_indexes": [0]}, "файлы нумеруются с 1"),
    ("create_order", {**ORDER, "deadline": 20261205}, "дата числом"),
    ("create_order", {**ORDER, "deadline": "к пятнице"}, "дата словами"),
    ("create_order", {**ORDER, "deadline": "05.12.2026"}, "дата не ГГГГ-ММ-ДД"),
    ("update_order", {"deadline": "2026-13-45"}, "несуществующая дата"),
    ("crete_order", ORDER, "неизвестный инструмент"),
    ("create_order", {**ORDER, "volume_unit": "lines"}, "неизвестная единица объёма"),
    ("update_order", {}, "нечего менять"),
    ("update_order", {"file_indexes": [1]}, "файлы через update_order не меняются"),
    ("get_order_status", {"order_id": "123"}, "у статуса нет аргументов"),
    ("escalate_to_manager", {"reason": "клиент злится"}, "свободный текст вместо enum"),
    (
        "escalate_to_manager",
        {"reason": "complaint", "severity": "urgent"},
        "severity убран",
    ),
]


@pytest.mark.parametrize(
    ("name", "arguments", "why"), INVALID, ids=[case[2] for case in INVALID]
)
def test_invalid_calls(name, arguments, why):
    assert validate_call(name, arguments), why
