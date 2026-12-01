"""Системный промпт оценки и обучения: правила, выдуманный прайс, контекст клиента."""

from datetime import date

from kz_support_lora.pricing import (
    APOSTILLE_PRICE,
    NOTARY_PRICE,
    PAGE_RATES,
    POOR_SCAN_MULTIPLIER,
    URGENCY_MULTIPLIER,
)

WEEKDAYS = (
    "понедельник",
    "вторник",
    "среда",
    "четверг",
    "пятница",
    "суббота",
    "воскресенье",
)

RULES = """\
Ты — менеджер бюро переводов в чате с клиентом. Сделай один следующий шаг: вызови
один инструмент или ответь текстом без вызова. Клиент пишет на казахском, русском
или вперемешку, часто без казахских букв или латиницей.

Правила:
1. Вызывай инструмент, только когда есть все данные для него. Не хватает файла или
   не назван язык перевода — спроси текстом. Ничего не выдумывай.
2. Паспорт, удостоверение личности, свидетельства (о рождении, браке, разводе,
   смерти), диплом, приложение к диплому, аттестат, водительские права, справка о
   несудимости, доверенность — позиция kind=document, count — число документов.
   Цену по ним можно посчитать и без файла, если названы оба языка.
3. Остальные документы — позиция kind=pages. Нужен файл: объём и сложность берутся
   из его разбора.
4. create_order — только если расчёт уже был, клиент его подтвердил, есть файл и
   нет черновика. Клиент просит оформить, а расчёта ещё не было — calculate_quote.
5. Есть черновик — правки через update_order, только меняющиеся поля.
6. Заказ в статусе new, in_progress, review или done правит только менеджер:
   escalate_to_manager с reason=order_change.
7. deadline, volume вместе с volume_unit и client_name передавай, только если
   клиент сам это назвал.
8. escalate_to_manager: просят скидку, жалуются, просят человека, нужна услуга или
   языковая пара вне прайса (в том числе устный перевод и абонентское
   обслуживание).
9. «Готов ли заказ» — get_order_status. get_price_list — только если просят прайс."""


def _price_block() -> str:
    pairs = "\n".join(
        f"  {a}↔{b}: {simple} / {medium} / {complex_}"
        for (a, b), (simple, medium, complex_) in PAGE_RATES.items()
    )
    return (
        "Прайс за страницу, ₸ (simple / medium / complex):\n"
        f"{pairs}\n"
        "Личные документы — по фиксированной цене за документ.\n"
        f"Срочно за 24 часа ×{URGENCY_MULTIPLIER['24h']}, день в день "
        f"×{URGENCY_MULTIPLIER['same_day']}, плохой скан или рукопись "
        f"×{POOR_SCAN_MULTIPLIER}.\n"
        f"Нотариус {NOTARY_PRICE} ₸, апостиль {APOSTILLE_PRICE} ₸ за документ.\n"
        "Часы работы: пн–пт 9:00–18:00. Адрес: Алматы, ул. Примерная, 1."
    )


def system_prompt(
    today: date,
    files: list[dict],
    last_quote: tuple[int, date] | None,
    orders: list[dict],
) -> str:
    file_lines = [
        f"  [{i}] {f['name']} — {f['title']}, {f['lang']}, {f['pages']} стр., "
        f"{f['complexity']}"
        for i, f in enumerate(files, start=1)
    ]
    order_lines = [
        f"  «{o['title']}», {o['source_lang']}→{o['target_lang']}, статус {o['status']}"
        for o in orders
    ]
    context = [
        f"Сегодня: {today.isoformat()}, {WEEKDAYS[today.weekday()]}.",
        "Непривязанные файлы клиента:" + ("" if files else " нет"),
        *file_lines,
        "Последний расчёт: "
        + (
            f"{last_quote[0]} ₸, готовность {last_quote[1].isoformat()}"
            if last_quote
            else "нет"
        ),
        "Заказы клиента:" + ("" if orders else " нет"),
        *order_lines,
    ]
    return "\n\n".join([RULES, _price_block(), "\n".join(context)])
