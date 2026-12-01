"""Каноническая форма вызова: коды языков и значения по умолчанию.

Алиасы языков — из прода (`app/language_codes.py`).
"""

_RU_NAMES = {
    "en": "английский", "tr": "турецкий", "de": "немецкий", "fr": "французский",
    "es": "испанский", "it": "итальянский", "pt": "португальский", "pl": "польский",
    "cs": "чешский", "bg": "болгарский", "hu": "венгерский", "ro": "румынский",
    "sr": "сербский", "lt": "литовский", "et": "эстонский", "lv": "латышский",
    "el": "греческий", "nl": "нидерландский", "sk": "словацкий", "sl": "словенский",
    "da": "датский", "no": "норвежский", "fi": "финский", "sv": "шведский",
    "zh": "китайский", "ko": "корейский", "ar": "арабский", "fa": "фарси",
    "ps": "пушту", "hi": "хинди", "he": "иврит", "uk": "украинский",
    "be": "белорусский", "uz": "узбекский", "ky": "кыргызский", "tg": "таджикский",
    "tk": "туркменский", "az": "азербайджанский", "hy": "армянский", "ka": "грузинский",
    "kk": "казахский", "ru": "русский",
}  # fmt: skip

_ALIASES = {
    **{code: code for code in _RU_NAMES},
    **{name: code for code, name in _RU_NAMES.items()},
    "kazakh": "kk",
    "kz": "kk",
    "russian": "ru",
    "rus": "ru",
    "english": "en",
    "eng": "en",
    "uzbek": "uz",
    "chinese": "zh",
    "korean": "ko",
    "turkish": "tr",
    "german": "de",
}

# Для update_order значений по умолчанию нет: отсутствие поля значит «не менять».
DEFAULTS = {
    "calculate_quote": {
        "urgency": "none",
        "notary_count": 0,
        "apostille_count": 0,
        "poor_scan": False,
    },
    "create_order": {
        "deadline": None,
        "volume": None,
        "volume_unit": None,
        "client_name": None,
    },
}


def normalize_lang(value):
    """Код или название языка → код. Незнакомое значение остаётся как есть."""
    if not isinstance(value, str):
        return value
    cleaned = value.strip().lower()
    return _ALIASES.get(cleaned, cleaned)


def _normalize_langs(fields: dict) -> dict:
    return {
        key: normalize_lang(value) if key in ("source_lang", "target_lang") else value
        for key, value in fields.items()
    }


def canonicalize(call: dict) -> dict:
    """`{"name", "arguments"}` → то же с кодами языков и значениями по умолчанию.

    Явный `null` равен отсутствию поля. Не-словарь в arguments (сломанный JSON)
    возвращается без изменений.
    """
    name, arguments = call["name"], call["arguments"]
    if not isinstance(arguments, dict):
        return call
    arguments = _normalize_langs({k: v for k, v in arguments.items() if v is not None})
    if isinstance(arguments.get("items"), list):
        arguments["items"] = [
            _normalize_langs(item) if isinstance(item, dict) else item
            for item in arguments["items"]
        ]
    return {"name": name, "arguments": {**DEFAULTS.get(name, {}), **arguments}}
