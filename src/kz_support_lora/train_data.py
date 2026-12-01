"""Обучающие и валидационные данные: тексты пишет Claude (учитель) по карточкам.

    uv run python -m kz_support_lora.train_data generate [--limit 100]
    uv run python -m kz_support_lora.train_data build
    uv run python -m kz_support_lora.train_data dedup
    uv run python -m kz_support_lora.train_data filter   # после решения по дублям

`generate` продолжает с того же места после обрыва или лимита подписки.
"""

import argparse
import json
import random
import re
from pathlib import Path

from rapidfuzz import fuzz

from kz_support_lora.cards import STYLES, generate, render
from kz_support_lora.collect import context, problems
from kz_support_lora.infer import claude_call
from kz_support_lora.normalization import canonicalize
from kz_support_lora.synthetic import parse_answer

TRAIN_DIR = Path("data/train")
TEST_PATH = Path("data/synth/test.jsonl")
SPLITS = {"train": (4000, 1001), "valid": (400, 1002)}  # карточек, seed
BATCH = 25
SWAP_SHARE = 0.5
SIMILARITY = 90
MAX_COPIES = 5  # одинаковых текстов клиента в обучении

# ә→а, қ→к … (SPEC «Данные»)
_SWAP = str.maketrans("әқғүұіөңһӘҚҒҮҰІӨҢҺ", "акгууионхАКГУУИОНХ")

# Латинская буква внутри кириллического слова: сбой модели («саlыныz»).
_CYRILLIC = "а-яёәқғүұіөңһ"
_MIXED_WORD = re.compile(rf"[a-z][{_CYRILLIC}]|[{_CYRILLIC}][a-z]", flags=re.IGNORECASE)

SYSTEM = """\
Ты пишешь обучающие данные: переписку клиентов бюро переводов в Казахстане в WhatsApp.
Для каждого элемента списка messages напиши один текст по полю task в стиле style.

Требования к сообщениям клиента:
- пиши как живой человек: коротко, разговорно, иногда без знаков препинания и с
  опечатками; формулировки в разных элементах должны заметно отличаться;
- не копируй task дословно;
- передай всё, что сказано в task, и не добавляй новых деталей (сроков, имён,
  языков, количества);
- context показывает, что уже было в переписке.

Если key равен reply, это не клиент, а ответ менеджера на последнее сообщение
клиента: одно-два предложения на языке клиента, без цен и без обещаний, которых нет
в context. Офис: Алматы, ул. Примерная, 1; часы работы пн–пт 9:00–18:00.

Верни только JSON без пояснений: {"<card>": {"<key>": "<текст>"}}."""

# Что должен сделать менеджер, когда правильный шаг — ответить текстом.
REPLY_HINTS = {
    "text_greeting": "Поздоровайся и спроси, что нужно перевести.",
    "text_no_file": "Попроси прислать файл или фото документа.",
    "text_no_target": "Спроси, на какой язык перевести.",
    "text_order_without_file": "Попроси прислать файл: без него заказ не оформить.",
    "text_question": "Ответь на сообщение клиента.",
    "text_thanks": "Коротко попрощайся.",
}


def read_cards(split: str, directory: Path) -> list[dict]:
    """Карточки замораживаются в файле: код генератора может измениться."""
    path = directory / f"{split}_cards.jsonl"
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        size, seed = SPLITS[split]
        path.write_text(
            "".join(
                json.dumps(card, ensure_ascii=False) + "\n"
                for card in generate(size, seed=seed, prefix=split)
            ),
            encoding="utf-8",
        )
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def items(card: dict) -> list[dict]:
    """Что просить у учителя по одной карточке."""
    wanted = [
        {
            "card": card["id"],
            "key": slot["key"],
            "style": STYLES[card["style"]],
            "context": context(card, slot["key"]),
            "task": slot["task"],
        }
        for slot in card["slots"]
    ]
    if card["gold"] is None:
        wanted.append(
            {
                "card": card["id"],
                "key": "reply",
                "style": STYLES[card["style"]],
                "context": f"Ответ после сообщения {card['slots'][-1]['key']}.",
                "task": REPLY_HINTS[card["situation"]],
            }
        )
    return wanted


def read_texts(split: str, directory: Path) -> dict[str, dict[str, str]]:
    texts: dict[str, dict[str, str]] = {}
    for path in sorted((directory / "raw").glob(f"{split}_*.json")):
        for card, values in json.loads(path.read_text("utf-8")).items():
            if isinstance(values, dict):
                texts[card] = {k: v for k, v in values.items() if isinstance(v, str)}
    return texts


def card_problems(card: dict, texts: dict[str, str]) -> list[str]:
    client = {k: v for k, v in texts.items() if k != "reply"}
    found = problems(card, client)
    if card["gold"] is None and not texts.get("reply", "").strip():
        found.append(f"{card['id']}: нет ответа менеджера")
    if any(_MIXED_WORD.search(text) for text in texts.values()):
        found.append(f"{card['id']}: латиница и кириллица в одном слове")
    return found


def pending(cards: list[dict], texts: dict) -> list[dict]:
    return [c for c in cards if card_problems(c, texts.get(c["id"], {}))]


def generate_split(
    split: str, directory: Path, limit: int | None = None, ask=claude_call
) -> int:
    """Пишет недостающие тексты, возвращает число карточек без годных текстов."""
    cards = read_cards(split, directory)[:limit]
    raw = directory / "raw"
    raw.mkdir(exist_ok=True)
    # Три прохода: второй и третий переписывают карточки, не прошедшие проверки.
    for attempt in range(3):
        todo = pending(cards, read_texts(split, directory))
        if not todo:
            break
        print(f"{split}: проход {attempt + 1}, карточек {len(todo)}", flush=True)
        number = len(list(raw.glob(f"{split}_*.json")))
        failures = 0
        for start in range(0, len(todo), BATCH):
            wanted = [i for card in todo[start : start + BATCH] for i in items(card)]
            body = json.dumps({"messages": wanted}, ensure_ascii=False)
            answer = ask(SYSTEM, body)
            try:
                data = parse_answer(answer["raw"])
            except ValueError as error:
                print(f"ответ не разобран: {error}", flush=True)
                failures += 1
                if failures == 3:
                    raise RuntimeError("три неразобранных ответа подряд") from error
                continue
            failures = 0
            (raw / f"{split}_{number:04d}.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            number += 1
            done = min(start + BATCH, len(todo))
            print(f"{split}: {done} из {len(todo)}", flush=True)
    return len(pending(cards, read_texts(split, directory)))


def swapped_ids(cards: list[dict]) -> set[str]:
    """Половина карточек стилей «казахский» и «смесь» — под замену букв."""
    eligible = [c["id"] for c in cards if c["style"] in ("kk", "mixed")]
    return set(random.Random(0).sample(eligible, round(len(eligible) * SWAP_SHARE)))


def example(card: dict, texts: dict[str, str], swap: bool) -> dict:
    """Карточка с текстами → пример обучения: последнее сообщение — ответ модели."""
    client = {k: v for k, v in texts.items() if k != "reply"}
    if swap:
        client = {k: v.translate(_SWAP) for k, v in client.items()}
    gold = card["gold"]
    if gold is None:
        target = {"role": "assistant", "content": texts["reply"]}
    else:
        # canonicalize подставляет значения по умолчанию; null схема не принимает
        call = canonicalize(gold)
        arguments = {k: v for k, v in call["arguments"].items() if v is not None}
        function = {
            "name": call["name"],
            "arguments": json.dumps(arguments, ensure_ascii=False),
        }
        target = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_t", "type": "function", "function": function}],
        }
    return {
        **{k: card[k] for k in ("id", "class", "situation", "style")},
        "swapped": swap,
        "messages": [*render(card, client), target],
    }


def build(directory: Path = TRAIN_DIR) -> dict[str, int]:
    """train.jsonl (с заменой букв), train_noswap.jsonl и valid.jsonl (без замены)."""
    sizes = {}
    for name, split, swap in (
        ("train", "train", True),
        ("train_noswap", "train", False),
        ("valid", "valid", False),
    ):
        cards = read_cards(split, directory)
        texts = read_texts(split, directory)
        chosen = swapped_ids(cards) if swap else set()
        rows = [
            example(card, texts[card["id"]], card["id"] in chosen)
            for card in cards
            if card["id"] in texts and not card_problems(card, texts[card["id"]])
        ]
        (directory / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
        sizes[name] = len(rows)
    return sizes


def _client_text(messages: list[dict]) -> str:
    text = " ".join(
        m["content"]
        for m in messages
        if m["role"] == "user" and not m["content"].startswith("[файл")
    )
    return " ".join("".join(c for c in text.lower() if c.isalnum() or c == " ").split())


def similar_pairs(left: list[dict], right: list[dict] | None = None) -> list[tuple]:
    """Пары с похожестью текстов клиента выше порога (внутри left или left×right)."""
    a = [(row["id"], _client_text(row["messages"])) for row in left]
    b = a if right is None else [(r["id"], _client_text(r["messages"])) for r in right]
    pairs = []
    for i, (first_id, first) in enumerate(a):
        for second_id, second in b[i + 1 :] if right is None else b:
            score = fuzz.ratio(first, second, score_cutoff=SIMILARITY)
            if score:
                pairs.append((round(score), first_id, second_id, first, second))
    return sorted(pairs, reverse=True)


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def dedup(directory: Path = TRAIN_DIR, test_path: Path = TEST_PATH) -> None:
    """Отчёт со всеми парами; удалять ли что-то, решает человек."""
    train, test = _read(directory / "train_noswap.jsonl"), _read(test_path)
    for name, pairs in (
        ("dups_train", similar_pairs(train)),
        ("dups_test_train", similar_pairs(test, train)),
    ):
        lines = [
            f"{score}\t{x}\t{y}\t{first}\t{second}"
            for score, x, y, first, second in pairs
        ]
        (directory / f"{name}.tsv").write_text("\n".join(lines), encoding="utf-8")
        exact = sum(p[0] == 100 for p in pairs)
        involved = len({p[1] for p in pairs})
        print(
            f"{name}: пар {len(pairs)}, точных {exact}, примеров слева в парах {involved}"
        )


def filter_train(directory: Path = TRAIN_DIR, test_path: Path = TEST_PATH) -> dict:
    """Решение по дублям: убрать похожее на тест, оставить до MAX_COPIES копий текста.

    Убранное сохраняется в `removed.tsv`. Тест и валидация не меняются.
    """
    plain = _read(directory / "train_noswap.jsonl")
    leaks = {p[2] for p in similar_pairs(_read(test_path), plain)}
    copies: dict[str, int] = {}
    removed, kept = [], set()
    for row in plain:
        text = _client_text(row["messages"])
        copies[text] = copies.get(text, 0) + 1
        if row["id"] in leaks:
            removed.append((row["id"], "похоже на тест", text))
        elif copies[text] > MAX_COPIES:
            removed.append((row["id"], "лишняя копия", text))
        else:
            kept.add(row["id"])
    for name in ("train", "train_noswap"):
        rows = [r for r in _read(directory / f"{name}.jsonl") if r["id"] in kept]
        (directory / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
    (directory / "removed.tsv").write_text(
        "\n".join("\t".join(r) for r in removed), encoding="utf-8"
    )
    return {"kept": len(kept), "removed": len(removed), "leaks": len(leaks)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["generate", "build", "dedup", "filter"])
    parser.add_argument("--limit", type=int, help="только первые N карточек train")
    args = parser.parse_args()
    if args.command == "build":
        print(build())
    elif args.command == "dedup":
        dedup()
    elif args.command == "filter":
        print(filter_train())
    else:
        splits = ["train"] if args.limit else list(SPLITS)
        for split in splits:
            left = generate_split(split, TRAIN_DIR, args.limit)
            print(f"{split}: без годных текстов {left}")


if __name__ == "__main__":
    main()
