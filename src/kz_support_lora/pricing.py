"""Выдуманный прайс (не прайс бюро) и расчёт для результатов `calculate_quote`."""

from datetime import date, timedelta

# Пара в обе стороны → ₸ за страницу: simple, medium, complex.
PAGE_RATES = {
    ("kk", "ru"): (1800, 2300, 2900),
    ("kk", "en"): (2900, 3600, 4500),
    ("ru", "en"): (2600, 3300, 4100),
    ("ru", "tr"): (3400, 4200, 5200),
    ("ru", "zh"): (4800, 5900, 7300),
}

DOCUMENT_PRICES = {
    "passport": 3500,
    "id_card": 3000,
    "birth_certificate": 3500,
    "marriage_certificate": 3500,
    "divorce_certificate": 3500,
    "death_certificate": 3500,
    "diploma": 4500,
    "diploma_supplement": 6500,
    "school_certificate": 4000,
    "driver_license": 3000,
    "criminal_record_certificate": 4000,
    "power_of_attorney": 5500,
}

NOTARY_PRICE = 3000
APOSTILLE_PRICE = 15000
APOSTILLE_DAYS = 5
URGENCY_MULTIPLIER = {"none": 1.0, "24h": 1.5, "same_day": 2.0}
POOR_SCAN_MULTIPLIER = 1.2


def partners(lang: str) -> list[str]:
    """Языки, на которые (и с которых) бюро переводит `lang`."""
    return [b if a == lang else a for a, b in PAGE_RATES if lang in (a, b)]


def _page_rate(source: str, target: str, complexity: str) -> int:
    rates = PAGE_RATES.get((source, target)) or PAGE_RATES[target, source]
    return rates[("simple", "medium", "complex").index(complexity)]


def _add_business_days(start: date, days: int) -> date:
    while days:
        start += timedelta(days=1)
        days -= start.weekday() < 5
    return start


def quote(arguments: dict, today: date) -> tuple[int, date]:
    """Аргументы `calculate_quote` → (сумма в ₸, дата готовности)."""
    total, pages = 0, 0
    for item in arguments["items"]:
        if item["kind"] == "document":
            total += DOCUMENT_PRICES[item["document"]] * item["count"]
            pages += item["count"]
        else:
            rate = _page_rate(
                item["source_lang"], item["target_lang"], item["complexity"]
            )
            total += rate * item["volume"]
            pages += item["volume"]
    urgency = arguments.get("urgency", "none")
    total *= URGENCY_MULTIPLIER[urgency]
    if arguments.get("poor_scan"):
        total *= POOR_SCAN_MULTIPLIER
    total += NOTARY_PRICE * arguments.get("notary_count", 0)
    total += APOSTILLE_PRICE * arguments.get("apostille_count", 0)

    days = {"none": 1 + pages // 8, "24h": 1, "same_day": 0}[urgency]
    if arguments.get("apostille_count"):
        days += APOSTILLE_DAYS
    return round(total), _add_business_days(today, days)
