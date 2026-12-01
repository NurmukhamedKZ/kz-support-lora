"""Метрики по сырым ответам: таблица в консоль и `<результаты>.report.json`.

python -m kz_support_lora.evaluate results/qwen4b.jsonl --test data/live/test.jsonl
"""

import argparse
import json
from pathlib import Path

from kz_support_lora.infer import read_jsonl
from kz_support_lora.metrics import report
from kz_support_lora.parsing import parse


def evaluate(
    examples: list[dict], results: list[dict], partial: bool = False, **kwargs
) -> dict:
    answers = {row["id"]: row for row in results}
    missing = [e["id"] for e in examples if e["id"] not in answers]
    if missing and not partial:
        raise SystemExit(
            f"нет ответов на {len(missing)} из {len(examples)} примеров; "
            "доделайте прогон или добавьте --partial"
        )
    scored = [
        {
            **example,
            "pred": parse(
                answers[example["id"]]["raw"], answers[example["id"]]["format"]
            ),
        }
        for example in examples
        if example["id"] in answers
    ]
    return report(scored, **kwargs)


def table(result: dict) -> str:
    metrics = list(result["all"]["metrics"])
    lines = [
        "| срез | n | вызовов | " + " | ".join(metrics) + " |",
        "|" + "---|" * (len(metrics) + 3),
    ]
    for name, group in result.items():
        cells = []
        for metric in metrics:
            value, interval = group["metrics"][metric], group["intervals"][metric]
            cells.append(
                "—"
                if value is None
                else f"{value:.1%} [{interval[0]:.0%}–{interval[1]:.0%}]"
            )
        lines.append(
            f"| {name} | {group['n']} | {group['calls']} | " + " | ".join(cells) + " |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    result = evaluate(
        read_jsonl(args.test), read_jsonl(args.results), partial=args.partial
    )
    print(table(result))
    args.results.with_suffix(".report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
