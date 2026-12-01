"""Схемы 6 инструментов агента бюро переводов в формате OpenAI `tools`.

Основа — прод (`Translate_agency/backend/app/agent/tools.py`) с изменениями из
SPEC «Изменения схемы относительно прода»: языки и документы — enum'ы кодов,
у позиции «по документу» нет `direction`, `escalate_to_manager.reason` — enum
без `severity`.
"""

from jsonschema import Draft202012Validator

# Канонические коды из прода (app/language_codes.py).
LANGUAGE_CODES = [
    "en",
    "tr",
    "de",
    "fr",
    "es",
    "it",
    "pt",
    "pl",
    "cs",
    "bg",
    "hu",
    "ro",
    "sr",
    "lt",
    "et",
    "lv",
    "el",
    "nl",
    "sk",
    "sl",
    "da",
    "no",
    "fi",
    "sv",
    "zh",
    "ko",
    "ar",
    "fa",
    "ps",
    "hi",
    "he",
    "uk",
    "be",
    "uz",
    "ky",
    "tg",
    "tk",
    "az",
    "hy",
    "ka",
    "kk",
    "ru",
]

# Выдуманный список документов с фиксированной ценой (цен в схеме нет).
DOCUMENTS = [
    "passport",
    "id_card",
    "birth_certificate",
    "marriage_certificate",
    "divorce_certificate",
    "death_certificate",
    "diploma",
    "diploma_supplement",
    "school_certificate",
    "driver_license",
    "criminal_record_certificate",
    "power_of_attorney",
]

ESCALATION_REASONS = [
    "discount_request",
    "service_not_in_price",
    "complaint",
    "wants_human",
    "order_change",
]

_LANG = {
    "type": "string",
    "enum": LANGUAGE_CODES,
    "description": "Код языка, например kk, ru, en",
}

_PAGES_ITEM = {
    "type": "object",
    "properties": {
        "kind": {"const": "pages"},
        "source_lang": _LANG,
        "target_lang": _LANG,
        "volume": {"type": "integer", "minimum": 1, "description": "Объём в страницах"},
        "complexity": {
            "type": "string",
            "enum": ["simple", "medium", "complex"],
            "description": "Берётся из разбора документа в контексте",
        },
    },
    "required": ["kind", "source_lang", "target_lang", "volume", "complexity"],
    "additionalProperties": False,
}

_DOCUMENT_ITEM = {
    "type": "object",
    "properties": {
        "kind": {"const": "document"},
        "document": {"type": "string", "enum": DOCUMENTS},
        "count": {
            "type": "integer",
            "minimum": 1,
            "description": "Сколько экземпляров",
        },
        "source_lang": _LANG,
        "target_lang": _LANG,
    },
    "required": ["kind", "document", "count", "source_lang", "target_lang"],
    "additionalProperties": False,
}

# Поля черновика, которые можно задать при создании и поменять в update_order.
_ORDER_FIELDS = {
    "title": {
        "type": "string",
        "minLength": 1,
        "description": "Короткое название, например «Перевод диплома»",
    },
    "source_lang": _LANG,
    "target_lang": _LANG,
    "deadline": {
        "type": "string",
        "format": "date",
        "description": "ГГГГ-ММ-ДД; только если клиент сам назвал дату",
    },
    "volume": {"type": "integer", "minimum": 1},
    "volume_unit": {"type": "string", "enum": ["words", "pages", "chars"]},
    "brief": {"type": "string", "description": "Комментарий для переводчика"},
}


def _tool(name: str, description: str, parameters: dict | None = None) -> dict:
    params = {"type": "object", "properties": {}, "additionalProperties": False}
    params.update(parameters or {})
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": params},
    }


TOOLS = [
    _tool(
        "calculate_quote",
        "Считает стоимость в тенге и срок. Все позиции заказа — одним вызовом. "
        "Документ из списка — позиция kind=document, иначе — kind=pages.",
        {
            "properties": {
                "items": {
                    "type": "array",
                    "minItems": 1,
                    "items": {"oneOf": [_PAGES_ITEM, _DOCUMENT_ITEM]},
                },
                "urgency": {"type": "string", "enum": ["none", "24h", "same_day"]},
                "notary_count": {"type": "integer", "minimum": 0},
                "apostille_count": {"type": "integer", "minimum": 0},
                "poor_scan": {
                    "type": "boolean",
                    "description": "Рукописный текст или плохой скан",
                },
            },
            "required": ["items"],
        },
    ),
    _tool("get_price_list", "Показывает прайс. Только если клиент явно просит прайс."),
    _tool(
        "create_order",
        "Создаёт черновик заказа после того, как клиент подтвердил сводку. "
        "Только если черновика ещё нет; иначе — update_order.",
        {
            "properties": {
                **_ORDER_FIELDS,
                "file_indexes": {
                    "type": "array",
                    "minItems": 1,
                    "items": {"type": "integer", "minimum": 1},
                    "description": "Номера файлов клиента из контекста",
                },
                "client_name": {"type": "string", "minLength": 1},
            },
            "required": [
                "title",
                "source_lang",
                "target_lang",
                "file_indexes",
                "brief",
            ],
        },
    ),
    _tool(
        "update_order",
        "Правит черновик заказа. Передавай только поля, которые меняются. "
        "Опубликованный заказ правит только менеджер — escalate_to_manager.",
        {"properties": _ORDER_FIELDS, "minProperties": 1},
    ),
    _tool("get_order_status", "Статусы заказов клиента."),
    _tool(
        "escalate_to_manager",
        "Передаёт диалог менеджеру: скидка, услуга или языковая пара вне прайса, жалоба, "
        "клиент просит человека, правка опубликованного заказа (order_change).",
        {
            "properties": {"reason": {"type": "string", "enum": ESCALATION_REASONS}},
            "required": ["reason"],
        },
    ),
]

TOOL_NAMES = [t["function"]["name"] for t in TOOLS]

_VALIDATORS = {
    t["function"]["name"]: Draft202012Validator(
        t["function"]["parameters"],
        # без него "format": "date" не проверяется, а только аннотирует
        format_checker=Draft202012Validator.FORMAT_CHECKER,
    )
    for t in TOOLS
}


def validate_call(name: str, arguments: dict) -> list[str]:
    """Ошибки вызова по схеме инструмента; пустой список — вызов валиден."""
    validator = _VALIDATORS.get(name)
    if validator is None:
        return [f"неизвестный инструмент: {name!r}"]
    return [error.message for error in validator.iter_errors(arguments)]
