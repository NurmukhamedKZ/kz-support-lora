"""Синтетический тест: карточки → промпты для Gemini → проверенный тест.

uv run python -m kz_support_lora.synthetic export
# каждый data/synth/prompt_NN.txt вставить в Gemini, ответ сохранить
# в data/synth/answer_NN.json
uv run python -m kz_support_lora.synthetic import
"""

import argparse
import json
import sys
from pathlib import Path

from kz_support_lora.cards import STYLES, generate, render
from kz_support_lora.collect import context, problems

SYNTH_DIR = Path("data/synth")
SIZE = 300
BATCH = 25
SEED = 2027

INSTRUCTIONS = """\
Ты пишешь сообщения клиентов бюро переводов в Казахстане для WhatsApp. Для каждого
элемента списка messages напиши одно сообщение клиента по полю task в стиле style.

Требования:
- пиши как живой человек: коротко, разговорно, иногда без знаков препинания и с
  опечатками; формулировки разные;
- не копируй task дословно;
- передай всё, что сказано в task, и не добавляй новых деталей (сроков, имён,
  языков, количества);
- context показывает, что уже было в переписке.

Верни только JSON без пояснений: {"<card>": {"<key>": "<текст>"}}.
"""


def export(directory: Path = SYNTH_DIR) -> None:
    cards_path = directory / "cards.jsonl"
    if cards_path.exists():
        sys.exit(f"{cards_path} уже есть, ничего не меняю")
    directory.mkdir(parents=True, exist_ok=True)
    cards = generate(SIZE, seed=SEED, prefix="synth")
    cards_path.write_text(
        "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cards),
        encoding="utf-8",
    )
    for number, start in enumerate(range(0, len(cards), BATCH), start=1):
        messages = [
            {
                "card": card["id"],
                "key": slot["key"],
                "style": STYLES[card["style"]],
                "context": context(card, slot["key"]),
                "task": slot["task"],
            }
            for card in cards[start : start + BATCH]
            for slot in card["slots"]
        ]
        body = json.dumps({"messages": messages}, ensure_ascii=False, indent=1)
        (directory / f"prompt_{number:02d}.txt").write_text(
            f"{INSTRUCTIONS}\n{body}\n", encoding="utf-8"
        )


def _parse_answer(text: str) -> dict:
    """JSON из ответа модели; обёртка из ``` и пояснения вокруг отбрасываются."""
    return json.loads(text[text.index("{") : text.rindex("}") + 1])


def collect(directory: Path = SYNTH_DIR) -> tuple[list[dict], list[str]]:
    texts: dict[str, dict[str, str]] = {}
    for path in sorted(directory.glob("answer_*.json")):
        texts.update(_parse_answer(path.read_text(encoding="utf-8")))
    examples, found = [], []
    lines = (directory / "cards.jsonl").read_text(encoding="utf-8").splitlines()
    for card in map(json.loads, lines):
        # модель может вернуть null или не строку: это «пусто»
        card_texts = {
            key: value
            for key, value in texts.get(card["id"], {}).items()
            if isinstance(value, str)
        }
        card_problems = problems(card, card_texts)
        found += card_problems
        if not card_problems:
            examples.append(
                {
                    **{k: card[k] for k in ("id", "class", "style", "files", "gold")},
                    "writer": "gemini",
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
    print(f"готово {len(examples)} из {SIZE}, проблем {len(found)}")
    (SYNTH_DIR / "test.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
