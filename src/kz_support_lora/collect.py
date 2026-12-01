"""Сбор живого теста: карточки → CSV для авторов → проверенный тест.

    uv run python -m kz_support_lora.collect export    # один раз
    uv run python -m kz_support_lora.collect import    # после заполнения CSV

Автор открывает свой CSV в Google Sheets и заполняет только колонку `text`.
"""

import argparse
import csv
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

from kz_support_lora.cards import STYLES, generate, render

LIVE_DIR = Path("data/live")
CARDS_PATH = LIVE_DIR / "cards.jsonl"
WRITERS = {"me": 150, "friend1": 25, "friend2": 25}  # карточек на автора
SEED = 2026
COLUMNS = ["card", "key", "style", "context", "task", "text"]

_KAZAKH = re.compile("[әқғүұіөңһ]", re.IGNORECASE)
_CYRILLIC = re.compile("[а-яёәқғүұіөңһ]", re.IGNORECASE)


def context(card: dict, key: str) -> str:
    """Диалог глазами клиента; отмечено место, для которого пишется `key`."""
    system = card["messages"][0]["content"].rsplit("\n\n", 1)[1]
    tasks = {"{" + s["key"] + "}": s for s in card["slots"]}
    lines = [system, "", "Переписка:"]
    for message in card["messages"][1:]:
        content = message["content"]
        if message["role"] == "tool" or "tool_calls" in message:
            continue
        if content in tasks:
            mine = tasks[content]["key"] == key
            content = ">>> ЭТО СООБЩЕНИЕ <<<" if mine else "(другое твоё сообщение)"
        speaker = "клиент" if message["role"] == "user" else "агент"
        lines.append(f"{speaker}: {content}")
    return "\n".join(lines)


def rows(card: dict) -> list[dict]:
    return [
        {
            "card": card["id"],
            "key": slot["key"],
            "style": STYLES[card["style"]],
            "context": context(card, slot["key"]),
            "task": slot["task"],
            "text": "",
        }
        for slot in card["slots"]
    ]


def problems(card: dict, texts: dict[str, str]) -> list[str]:
    """Ошибки в сообщениях одной карточки (SPEC «Проверка обучающих данных»)."""
    found = []
    style = card["style"]
    for slot in card["slots"]:
        text = texts.get(slot["key"], "").strip()
        where = f"{card['id']} {slot['key']}"
        if not text:
            found.append(f"{where}: пусто")
            continue
        if style in ("kk_ru_letters", "latin", "ru") and _KAZAKH.search(text):
            found.append(f"{where}: казахские буквы в стиле «{STYLES[style]}»")
        if style == "latin" and _CYRILLIC.search(text):
            found.append(f"{where}: кириллица в латинице")
        similarity = SequenceMatcher(None, text.lower(), slot["task"].lower()).ratio()
        if similarity > 0.8:
            found.append(f"{where}: почти дословно повторяет задание")
    written = " ".join(texts.values())
    if style == "kk" and written.strip() and not _KAZAKH.search(written):
        found.append(f"{card['id']}: в правильном казахском нет ни одной ә, қ, ғ…")
    return found


def export(directory: Path = LIVE_DIR) -> None:
    cards_path = directory / CARDS_PATH.name
    # Карточки замораживаются: повторный экспорт стёр бы уже написанные тексты.
    if cards_path.exists():
        sys.exit(f"{cards_path} уже есть, ничего не меняю")
    directory.mkdir(parents=True, exist_ok=True)
    cards = generate(sum(WRITERS.values()), seed=SEED, prefix="live")
    cards_path.write_text(
        "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cards),
        encoding="utf-8",
    )
    start = 0
    for writer, count in WRITERS.items():
        # utf-8-sig: иначе Excel показывает кириллицу кракозябрами
        with open(
            directory / f"{writer}.csv", "w", encoding="utf-8-sig", newline=""
        ) as f:
            out = csv.DictWriter(f, COLUMNS)
            out.writeheader()
            for card in cards[start : start + count]:
                out.writerows(rows(card))
        start += count


def collect(directory: Path = LIVE_DIR) -> tuple[list[dict], list[str]]:
    """(готовые примеры теста, список проблем) по всем заполненным CSV."""
    lines = (directory / CARDS_PATH.name).read_text(encoding="utf-8").splitlines()
    cards = [json.loads(line) for line in lines]
    texts: dict[str, dict[str, str]] = {}
    writers: dict[str, str] = {}
    for writer in WRITERS:
        with open(directory / f"{writer}.csv", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                texts.setdefault(row["card"], {})[row["key"]] = row["text"].strip()
                writers[row["card"]] = writer
    examples, found = [], []
    for card in cards:
        card_texts = texts.get(card["id"], {})
        card_problems = problems(card, card_texts)
        found += card_problems
        if not card_problems:
            examples.append(
                {
                    **{k: card[k] for k in ("id", "class", "style", "files", "gold")},
                    "writer": writers[card["id"]],
                    "messages": render(card, card_texts),
                }
            )
    return examples, found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["export", "import"])
    if parser.parse_args().command == "export":
        export()
        return
    examples, found = collect()
    print("\n".join(found))
    print(f"готово {len(examples)} из {sum(WRITERS.values())}, проблем {len(found)}")
    (LIVE_DIR / "test.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
