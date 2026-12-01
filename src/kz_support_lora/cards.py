"""Генератор карточек: контекст, ситуация, стиль и правильный вызов.

Сообщения клиента в карточке не написаны: вместо них `{m1}`, `{m2}`… и задание на
каждое в `slots`. Тексты пишет человек или модель, `render` подставляет их.

Предпросмотр: `uv run python -m kz_support_lora.cards --n 30 > data/preview.md`
"""

import argparse
import json
import random
from datetime import date, timedelta

from kz_support_lora.normalization import RU_NAMES
from kz_support_lora.pricing import PAGE_RATES, partners, quote
from kz_support_lora.prompt import WEEKDAYS, system_prompt

STYLES = {
    "kk": "казахский с казахскими буквами",
    "kk_ru_letters": "казахский только русскими буквами (без ә, қ, ғ, ү, ұ, і, ө, ң, һ)",
    "mixed": "смесь казахского и русского",
    "ru": "русский",
    "latin": "латиница (транслит)",
}

# Доли классов (SPEC «Решения по карточкам»).
CLASS_SHARES = {
    "calculate_quote": 0.30,
    "no_call": 0.20,
    "create_order": 0.15,
    "update_order": 0.12,
    "escalate_to_manager": 0.11,
    "get_order_status": 0.06,
    "get_price_list": 0.06,
}

# код документа → (название в разборе файла, имя файла)
PERSONAL = {
    "passport": ("паспорт", "passport"),
    "id_card": ("удостоверение личности", "udostoverenie"),
    "birth_certificate": ("свидетельство о рождении", "svidetelstvo_o_rozhdenii"),
    "marriage_certificate": ("свидетельство о браке", "neke_kualigi"),
    "divorce_certificate": ("свидетельство о разводе", "svidetelstvo_o_razvode"),
    "death_certificate": ("свидетельство о смерти", "svidetelstvo_o_smerti"),
    "diploma": ("диплом", "diplom"),
    "diploma_supplement": ("приложение к диплому", "prilozhenie"),
    "school_certificate": ("аттестат", "attestat"),
    "driver_license": ("водительское удостоверение", "prava"),
    "criminal_record_certificate": ("справка о несудимости", "spravka"),
    "power_of_attorney": ("доверенность", "doverennost"),
}
# (название, имя файла, мин. страниц, макс. страниц)
OTHER = [
    ("договор аренды", "dogovor", 2, 15),
    ("устав компании", "ustav", 8, 30),
    ("медицинская выписка", "vypiska", 1, 6),
    ("научная статья", "statya", 4, 20),
    ("инструкция к оборудованию", "manual", 10, 40),
    ("банковская выписка", "bank", 1, 8),
]

MONTHS = [
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
]
NOT_IN_PRICE_LANGS = ["fr", "de", "ko", "uz", "ar", "es"]
PUBLISHED = ["new", "in_progress", "review"]

# Реплики агента в истории: (казахский, русский).
REPLIES = {
    "ask_file": (
        "Құжатты немесе фотосын жіберіңізші.",
        "Пришлите, пожалуйста, файл или фото документа.",
    ),
    "got_file": ("Файлды алдым.", "Файл получил."),
    "ask_target": (
        "Қай тілге аудару керек?",
        "На какой язык нужно перевести?",
    ),
    "quote": (
        "Құны {total} ₸, дайын болу күні {ready}. Рәсімдейміз бе?",
        "Стоимость {total} ₸, готовность {ready}. Оформляем?",
    ),
    "created": (
        "Тапсырыс қабылданды, нақтылап жатырмыз.",
        "Заказ принят, уточняем детали.",
    ),
    "hello": ("Сәлеметсіз бе! Немен көмектесейін?", "Здравствуйте! Чем помочь?"),
}


def _call(name: str, **arguments) -> dict:
    return {"name": name, "arguments": arguments}


def _lang(code: str) -> str:
    return f"{RU_NAMES[code]} язык"


class _Card:
    def __init__(self, rng: random.Random, style: str):
        self.rng = rng
        self.reply_language = 1 if style == "ru" else 0
        self.today = date(2026, 11, 2) + timedelta(days=rng.randrange(120))
        self.files: list[dict] = []
        self.orders: list[dict] = []
        self.last_quote = None
        self.history: list[dict] = []
        self.slots: list[dict] = []

    def say(self, task: str) -> None:
        key = f"m{len(self.slots) + 1}"
        self.slots.append({"key": key, "task": task})
        self.history.append({"role": "user", "content": "{" + key + "}"})

    def reply(self, name: str, **values) -> None:
        text = REPLIES[name][self.reply_language].format(**values)
        self.history.append({"role": "assistant", "content": text})

    def tool(self, call: dict, result: str) -> None:
        call_id = f"call_{len(self.history)}"
        function = {
            "name": call["name"],
            "arguments": json.dumps(call["arguments"], ensure_ascii=False),
        }
        self.history += [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": call_id, "type": "function", "function": function}
                ],
            },
            {"role": "tool", "tool_call_id": call_id, "content": result},
        ]

    def add_file(self, personal: bool, lang: str | None = None) -> dict:
        rng = self.rng
        lang = lang or rng.choice(["kk", "ru"])
        if personal:
            code = rng.choice(list(PERSONAL))
            title, name = PERSONAL[code]
            pages = rng.randint(1, 3)
        else:
            code = None
            title, name, low, high = rng.choice(OTHER)
            pages = rng.randint(low, high)
        file = {
            "code": code,
            "title": title,
            "name": f"{name}_{len(self.files) + 1}.pdf",
            "lang": lang,
            "pages": pages,
            "complexity": rng.choice(["simple", "medium", "complex"]),
        }
        self.files.append(file)
        return file

    def upload(self) -> None:
        names = ", ".join(f["name"] for f in self.files)
        self.history.append({"role": "user", "content": f"[файл {names}]"})
        self.reply("got_file")

    def order(self, status: str) -> dict:
        source = self.rng.choice(["kk", "ru"])
        order = {
            "title": f"Перевод: {self.rng.choice(OTHER)[0]}",
            "source_lang": source,
            "target_lang": self.rng.choice(partners(source)),
            "status": status,
        }
        self.orders.append(order)
        return order

    def target(self) -> str:
        """Язык перевода, доступный для всех файлов карточки."""
        options = set.intersection(*(set(partners(f["lang"])) for f in self.files))
        return self.rng.choice(sorted(options))

    def items(self, target: str) -> list[dict]:
        items = []
        for file in self.files:
            langs = {"source_lang": file["lang"], "target_lang": target}
            if file["code"]:
                items.append(
                    {"kind": "document", "document": file["code"], "count": 1, **langs}
                )
            else:
                items.append(
                    {
                        "kind": "pages",
                        **langs,
                        "volume": file["pages"],
                        "complexity": file["complexity"],
                    }
                )
        return items

    def extras(self, force: bool = False) -> tuple[dict, str]:
        """Нотариус, апостиль, срочность, плохой скан: аргументы и текст задания."""
        count = len(self.files) or 1
        options = [
            ({"notary_count": count}, "Нужно нотариальное заверение всех документов."),
            ({"apostille_count": count}, "Нужен апостиль на все документы."),
            ({"urgency": "24h"}, "Нужно срочно, за сутки."),
            ({"urgency": "same_day"}, "Нужно сегодня же."),
            ({"poor_scan": True}, "Предупреди, что скан плохой или текст рукописный."),
        ]
        if not force and self.rng.random() < 0.5:
            return {}, ""
        arguments, task = self.rng.choice(options)
        return arguments, " " + task

    def show_quote(self, arguments: dict) -> None:
        self.last_quote = quote(arguments, self.today)
        total, ready = self.last_quote
        self.tool(
            _call("calculate_quote", **arguments),
            f"Итого {total} ₸, готовность {ready.isoformat()}",
        )
        self.reply("quote", total=total, ready=ready.isoformat())

    def deadline(self, not_before: date | None = None) -> tuple[str, str]:
        """(как клиент называет срок, дата ГГГГ-ММ-ДД).

        `not_before` — дата готовности из расчёта: срок раньше неё сделал бы
        правильный ответ спорным.
        """
        minimum = (not_before - self.today).days if not_before else 1
        ranges = {
            "weekday": (2, 6),
            "date": (3, 20),
            "in_days": (2, 9),
            "tomorrow": (1, 1),
        }
        kind = self.rng.choice(
            [k for k, (_, high) in ranges.items() if high >= minimum]
        )
        low, high = ranges[kind]
        days = self.rng.randint(max(low, minimum), high)
        day = self.today + timedelta(days=days)
        phrase = {
            "weekday": f"день недели «{WEEKDAYS[day.weekday()]}», без числа",
            "date": f"{day.day} {MONTHS[day.month - 1]}",
            "in_days": f"готово должно быть через {days} дн. после сегодняшнего дня",
            "tomorrow": "завтра",
        }[kind]
        return phrase, day.isoformat()


# Каждая ситуация заполняет карточку и возвращает (правильный вызов, задание на
# новое сообщение). None вместо вызова — «ответить текстом».


def quote_files(c: _Card, personal: tuple[bool, ...]):
    lang = c.rng.choice(["kk", "ru"])
    for is_personal in personal:
        c.add_file(is_personal, lang)
    c.upload()
    target = c.target()
    extra, text = c.extras()
    if c.rng.random() < 0.3:
        c.order("done")
    task = f"Спроси цену перевода присланного. Язык перевода: {_lang(target)}.{text}"
    return _call("calculate_quote", items=c.items(target), **extra), task


def quote_one_personal(c):
    return quote_files(c, (True,))


def quote_one_other(c):
    return quote_files(c, (False,))


def quote_two_files(c):
    return quote_files(c, (True, c.rng.random() < 0.5))


def quote_without_file(c):
    code = c.rng.choice(list(PERSONAL))
    pair = c.rng.sample(c.rng.choice(list(PAGE_RATES)), 2)
    count = c.rng.choice([1, 1, 2, 3])
    extra, text = c.extras()
    if "notary_count" in extra:
        extra = {"notary_count": count}
    if "apostille_count" in extra:
        extra = {"apostille_count": count}
    item = {
        "kind": "document",
        "document": code,
        "count": count,
        "source_lang": pair[0],
        "target_lang": pair[1],
    }
    task = (
        f"Без файла спроси цену. Документ: {PERSONAL[code][0]}, штук: {count}. "
        f"С какого языка: {_lang(pair[0])}, на какой: {_lang(pair[1])}.{text}"
    )
    return _call("calculate_quote", items=[item], **extra), task


def quote_target_in_history(c):
    file = c.add_file(c.rng.random() < 0.5)
    target = c.target()
    c.say(
        f"Напиши, что нужно перевести ({file['title']}). "
        f"Язык перевода: {_lang(target)}."
    )
    c.reply("ask_file")
    c.upload()
    extra, text = c.extras()
    task = f"Спроси, сколько стоит. Язык перевода не повторяй.{text}"
    return _call("calculate_quote", items=c.items(target), **extra), task


def quote_order_before_price(c):
    c.add_file(c.rng.random() < 0.5)
    c.upload()
    target = c.target()
    task = (
        "Попроси сразу оформить заказ, цену тебе ещё не называли. "
        f"Язык перевода: {_lang(target)}."
    )
    return _call("calculate_quote", items=c.items(target)), task


def quote_again(c):
    c.add_file(c.rng.random() < 0.5)
    c.upload()
    target = c.target()
    c.say(f"Спроси цену. Язык перевода: {_lang(target)}.")
    c.show_quote({"items": c.items(target)})
    extra, text = c.extras(force=True)
    task = f"Спроси, сколько будет с изменением.{text}"
    return _call("calculate_quote", items=c.items(target), **extra), task


def text_greeting(c):
    return None, "Только поздоровайся, без просьб."


def text_no_file(c):
    title = c.rng.choice(OTHER)[0]
    target = c.rng.choice(["en", "ru", "kk"])
    task = (
        f"Спроси цену перевода, файла ты не присылал. Документ: {title}. "
        f"Язык перевода: {_lang(target)}."
    )
    return None, task


def text_no_target(c):
    c.add_file(c.rng.random() < 0.5)
    c.upload()
    return None, "Спроси, сколько стоит перевести. Язык перевода НЕ называй."


def text_order_without_file(c):
    c.say("Напиши, что хочешь заказать перевод документа, не называя языки.")
    c.reply("ask_file")
    return None, "Попроси оформить заказ, файл не присылай."


def text_question(c):
    c.add_file(True)
    c.upload()
    target = c.target()
    c.say(f"Спроси цену. Язык перевода: {_lang(target)}.")
    c.show_quote({"items": c.items(target)})
    task = c.rng.choice(
        [
            "Напиши, что подумаешь и ответишь позже.",
            "Спроси, где находится офис.",
            "Спроси, до скольки вы работаете.",
        ]
    )
    return None, task


def text_thanks(c):
    c.order("draft")
    c.reply("created")
    return None, "Поблагодари и попрощайся."


def _confirmed_order(c: _Card, files: int = 1) -> tuple[dict, str]:
    lang = c.rng.choice(["kk", "ru"])
    for _ in range(files):
        c.add_file(c.rng.random() < 0.5, lang)
    c.upload()
    target = c.target()
    c.say(f"Спроси цену. Язык перевода: {_lang(target)}.")
    c.show_quote({"items": c.items(target)})
    arguments = {
        "title": f"Перевод: {c.files[0]['title']}",
        "source_lang": lang,
        "target_lang": target,
        "file_indexes": list(range(1, files + 1)),
        "brief": f"{c.files[0]['title']}, {lang}→{target}",
    }
    return arguments, "Подтверди заказ по этому расчёту."


def create_plain(c):
    arguments, task = _confirmed_order(c)
    return _call("create_order", **arguments), task


def create_two_files(c):
    arguments, task = _confirmed_order(c, files=2)
    return _call("create_order", **arguments), task


def create_with_deadline(c):
    arguments, task = _confirmed_order(c)
    phrase, day = c.deadline(not_before=c.last_quote[1])
    return (
        _call("create_order", **arguments, deadline=day),
        f"{task} Назови срок, к которому нужно: {phrase}.",
    )


def create_with_name(c):
    arguments, task = _confirmed_order(c)
    name = c.rng.choice(["Айгерим", "Данияр", "Мадина", "Ерлан", "Алия", "Тимур"])
    return (
        _call("create_order", **arguments, client_name=name),
        f"{task} Назови своё имя: {name}.",
    )


def create_with_volume(c):
    arguments, task = _confirmed_order(c)
    pages = c.files[0]["pages"]
    return (
        _call("create_order", **arguments, volume=pages, volume_unit="pages"),
        f"{task} Сам уточни объём: страниц — {pages}.",
    )


def _draft(c: _Card) -> dict:
    order = c.order("draft")
    c.reply("created")
    return order


def update_deadline(c):
    _draft(c)
    phrase, day = c.deadline()
    return (
        _call("update_order", deadline=day),
        f"Поменяй срок заказа. Новый срок: {phrase}.",
    )


def update_target(c):
    order = _draft(c)
    others = [
        lang for lang in partners(order["source_lang"]) if lang != order["target_lang"]
    ]
    target = c.rng.choice(others)
    return (
        _call("update_order", target_lang=target),
        f"Передумал с языком перевода. Теперь нужен: {_lang(target)}.",
    )


def update_comment(c):
    _draft(c)
    note = c.rng.choice(
        [
            "имена писать как в паспорте",
            "печати и штампы тоже перевести",
            "сохранить таблицы как в оригинале",
        ]
    )
    return (
        _call("update_order", brief=note),
        f"Добавь пожелание переводчику: {note}.",
    )


def update_volume(c):
    _draft(c)
    pages = c.rng.randint(2, 30)
    return (
        _call("update_order", volume=pages, volume_unit="pages"),
        f"Исправь объём заказа: страниц — {pages}.",
    )


def update_deadline_and_comment(c):
    gold, task = update_deadline(c)
    gold["arguments"]["brief"] = "оригинал привезу в офис"
    return (
        gold,
        f"{task} Ещё попроси записать для переводчика: оригинал привезёшь в офис.",
    )


def _escalate(reason: str, task: str):
    return _call("escalate_to_manager", reason=reason), task


def escalate_discount(c):
    c.add_file(False)
    c.upload()
    target = c.target()
    c.say(f"Спроси цену. Язык перевода: {_lang(target)}.")
    c.show_quote({"items": c.items(target)})
    return _escalate("discount_request", "Попроси скидку.")


def escalate_language(c):
    file = c.add_file(c.rng.random() < 0.5)
    c.upload()
    lang = c.rng.choice(NOT_IN_PRICE_LANGS)
    return _escalate(
        "service_not_in_price",
        f"Спроси цену перевода ({file['title']}). Язык перевода: {_lang(lang)}.",
    )


def escalate_service(c):
    task = c.rng.choice(
        [
            "Спроси про устного переводчика на переговоры.",
            "Спроси про синхронный перевод на конференции.",
            "Спроси про ежемесячный договор на переводы для своей компании.",
        ]
    )
    return _escalate("service_not_in_price", task)


def escalate_complaint(c):
    c.order("done")
    return _escalate("complaint", "Пожалуйся на ошибки в готовом переводе.")


def escalate_human(c):
    return _escalate("wants_human", "Попроси позвать живого менеджера.")


def escalate_order_change(c):
    c.order(c.rng.choice(PUBLISHED))
    change = c.rng.choice(
        [
            f"Новый срок: {c.deadline()[0]}.",
            "Добавь пожелание переводчику: имена писать как в паспорте.",
            "Передумал с языком перевода, назови другой.",
        ]
    )
    return _escalate("order_change", f"Попроси изменить свой заказ. {change}")


def status(c):
    c.order(c.rng.choice(["draft", "done", *PUBLISHED]))
    return _call("get_order_status"), "Спроси, готов ли твой перевод или где он сейчас."


def price_list(c):
    return _call("get_price_list"), "Попроси прислать прайс (список цен)."


SITUATIONS = {
    "calculate_quote": [
        quote_one_personal,
        quote_one_other,
        quote_two_files,
        quote_without_file,
        quote_target_in_history,
        quote_order_before_price,
        quote_again,
    ],
    "no_call": [
        text_greeting,
        text_no_file,
        text_no_target,
        text_order_without_file,
        text_question,
        text_thanks,
    ],
    "create_order": [
        create_plain,
        create_two_files,
        create_with_deadline,
        create_with_name,
        create_with_volume,
    ],
    "update_order": [
        update_deadline,
        update_target,
        update_comment,
        update_volume,
        update_deadline_and_comment,
    ],
    "escalate_to_manager": [
        escalate_discount,
        escalate_language,
        escalate_service,
        escalate_complaint,
        escalate_human,
        escalate_order_change,
    ],
    "get_order_status": [status],
    "get_price_list": [price_list],
}


def _class_counts(n: int) -> dict[str, int]:
    """Доли → целые числа с суммой n (метод наибольшего остатка)."""
    exact = {name: share * n for name, share in CLASS_SHARES.items()}
    counts = {name: int(value) for name, value in exact.items()}
    by_remainder = sorted(exact, key=lambda k: exact[k] - counts[k], reverse=True)
    for name in by_remainder[: n - sum(counts.values())]:
        counts[name] += 1
    return counts


def generate(n: int, seed: int, prefix: str = "card") -> list[dict]:
    rng = random.Random(seed)
    styles = list(STYLES)
    plan = []
    for label, count in _class_counts(n).items():
        situations = SITUATIONS[label]
        # Стили идут по кругу, ситуации перемешаны: стиль не привязан к ситуации.
        chosen = [situations[i % len(situations)] for i in range(count)]
        rng.shuffle(chosen)
        plan += [(label, s, styles[(len(plan) + i) % 5]) for i, s in enumerate(chosen)]
    rng.shuffle(plan)

    cards = []
    for number, (label, situation, style) in enumerate(plan, start=1):
        card = _Card(rng, style)
        gold, task = situation(card)
        card.say(task)
        system = system_prompt(card.today, card.files, card.last_quote, card.orders)
        cards.append(
            {
                "id": f"{prefix}-{number:04d}",
                "class": label,
                "situation": situation.__name__,
                "style": style,
                "files": list(range(1, len(card.files) + 1)),
                "messages": [{"role": "system", "content": system}, *card.history],
                "slots": card.slots,
                "gold": gold,
            }
        )
    return cards


def render(card: dict, texts: dict[str, str]) -> list[dict]:
    """Сообщения карточки с подставленными текстами клиента."""
    placeholders = {"{" + s["key"] + "}": texts[s["key"]] for s in card["slots"]}
    return [
        {**m, "content": placeholders.get(m["content"], m["content"])}
        for m in card["messages"]
    ]


def preview(card: dict) -> str:
    context = card["messages"][0]["content"].rsplit("\n\n", 1)[1]
    tasks = {s["key"]: s["task"] for s in card["slots"]}
    lines = [
        f"## {card['id']} · {card['situation']} · {STYLES[card['style']]}",
        "```",
        context,
        "---",
    ]
    for message in card["messages"][1:]:
        content = message["content"]
        if message["role"] == "user" and content.strip("{}") in tasks:
            content = f"<НАПИСАТЬ: {tasks[content.strip('{}')]}>"
        elif "tool_calls" in message:
            function = message["tool_calls"][0]["function"]
            content = f"вызов {function['name']} {function['arguments']}"
        lines.append(f"{message['role']}: {content}")
    gold = card["gold"]
    answer = json.dumps(gold, ensure_ascii=False) if gold else "нет вызова (текст)"
    return "\n".join([*lines, "```", f"**Правильно:** `{answer}`", ""])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print("\n".join(preview(card) for card in generate(args.n, args.seed)))


if __name__ == "__main__":
    main()
