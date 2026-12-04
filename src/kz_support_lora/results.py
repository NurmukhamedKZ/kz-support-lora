"""Таблицы результатов для README из сохранённых ответов моделей.

uv run python -m kz_support_lora.results            # печать
uv run python -m kz_support_lora.results --readme   # заменить блок в README.md
"""

import argparse
import random
import statistics
from pathlib import Path

from kz_support_lora.evaluate import evaluate
from kz_support_lora.infer import read_jsonl
from kz_support_lora.metrics import score
from kz_support_lora.parsing import parse

TEST = Path("data/synth/test.jsonl")
TUNED_4B = "results/train/qwen4b_lora/answers.jsonl"
TUNED_1P7B = "results/qwen1p7b/qwen1p7b/answers.jsonl"
NO_SWAP = "results/noswap/noswap/answers.jsonl"
# (подпись, файл, вход: полный промпт со схемами или короткий)
MAIN = [
    ("Qwen3-4B, без примеров", "results/kaggle/qwen4b.jsonl", "полный"),
    ("Qwen3-4B, 7 примеров в промпте", "results/kaggle/qwen4b_fewshot.jsonl", "полный"),
    ("Qwen3-1.7B, без примеров", "results/kaggle/qwen1.7b.jsonl", "полный"),
    (
        "Llama-3.1-KazLLM-1.0-8B, без примеров",
        "results/kazllm/kazllm/answers.jsonl",
        "полный",
    ),
    ("Claude Sonnet 5.5 (учитель)", "results/claude.jsonl", "полный"),
    ("**Qwen3-4B + LoRA**", "results/train/qwen4b_lora/answers.jsonl", "короткий"),
    ("**Qwen3-1.7B + LoRA**", "results/qwen1p7b/qwen1p7b/answers.jsonl", "короткий"),
    (
        "Qwen3-4B + LoRA, без замены букв",
        "results/noswap/noswap/answers.jsonl",
        "короткий",
    ),
]
CURVE = [
    (500, "results/n500/n500/answers.jsonl"),
    (1000, "results/n1000/n1000/answers.jsonl"),
    (2000, "results/n2000/n2000/answers.jsonl"),
    (3749, "results/train/qwen4b_lora/answers.jsonl"),
]
STYLES = {
    "kk": "казахский",
    "kk_ru_letters": "каз. рус. буквами",
    "mixed": "смесь",
    "ru": "русский",
    "latin": "латиница",
}
METRICS = [
    ("tool_accuracy", "инструмент"),
    ("argument_f1", "F1 арг."),
    ("valid_call_rate", "валидный вызов"),
    ("invented_rate", "выдуманные арг."),
]
BOOT = 2000


def pct(value) -> str:
    return "—" if value is None else f"{value:.1%}"


def cell(group: dict, metric: str) -> str:
    low, high = group["intervals"][metric]
    return f"{pct(group['metrics'][metric])} [{low:.0%}–{high:.0%}]"


def report(path: str) -> tuple[dict, float]:
    results = read_jsonl(Path(path))
    seconds = statistics.median(r["seconds"] for r in results)
    return evaluate(read_jsonl(TEST), results, resamples=BOOT), seconds


def exact_flags(path: str) -> dict[str, bool]:
    test = {e["id"]: e for e in read_jsonl(TEST)}
    return {
        r["id"]: score(
            test[r["id"]]["gold"], parse(r["raw"], r["format"]), test[r["id"]]["files"]
        )["exact"]
        for r in read_jsonl(Path(path))
    }


def paired_difference(first: str, second: str) -> tuple[float, float, float]:
    """exact match (first − second) в п.п. и 95% интервал по парной бутстрэп-выборке."""
    a, b = exact_flags(first), exact_flags(second)
    diffs = [int(a[i]) - int(b[i]) for i in sorted(a)]
    rng = random.Random(0)
    boots = sorted(
        sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(5000)
    )
    return 100 * sum(diffs) / len(diffs), 100 * boots[125], 100 * boots[4875]


def tables() -> str:
    lines = [
        "Тест: 300 синтетических примеров (Gemini), 95% бутстрэп-интервалы в скобках.",
        "",
        "| Модель | Вход | Exact match | "
        + " | ".join(name for _, name in METRICS)
        + " | с/пример* |",
        "|---|---|---|" + "---|" * len(METRICS) + "---|",
    ]
    per_style = [
        "",
        "Exact match по стилям письма (по 60 примеров на стиль, интервалы широкие):",
        "",
        "| Модель | " + " | ".join(STYLES.values()) + " |",
        "|---|" + "---|" * len(STYLES),
    ]
    for label, path, prompt in MAIN:
        if not Path(path).exists():
            continue
        rep, seconds = report(path)
        total = rep["all"]
        lines.append(
            f"| {label} | {prompt} | {cell(total, 'exact_match')} | "
            + " | ".join(cell(total, key) for key, _ in METRICS)
            + f" | {seconds:.1f} |"
        )
        per_style.append(
            f"| {label} | "
            + " | ".join(pct(rep[s]["metrics"]["exact_match"]) for s in STYLES)
            + " |"
        )
    lines += [
        "",
        "\\* медиана на T4 через transformers: сравнивать только внутри одинакового входа.",
    ]

    curve = [
        "",
        "Кривая по объёму обучающих данных (Qwen3-4B + LoRA, 3 эпохи):",
        "",
        "| Примеров | Exact match |",
        "|---|---|",
    ]
    for size, path in CURVE:
        if Path(path).exists():
            curve.append(f"| {size} | {cell(report(path)[0]['all'], 'exact_match')} |")

    teacher = "results/claude.jsonl"
    gaps = [
        "",
        "Разница с Claude по exact match (парный бутстрэп, п.п.; ноль в интервале = неотличимо):",
        "",
    ]
    for label, path in (
        ("Qwen3-4B + LoRA", TUNED_4B),
        ("Qwen3-1.7B + LoRA", TUNED_1P7B),
    ):
        diff, low, high = paired_difference(teacher, path)
        gaps.append(f"- Claude − {label}: {diff:+.1f} [{low:+.1f}…{high:+.1f}]")
    diff, low, high = paired_difference(TUNED_4B, NO_SWAP)
    gaps.append(
        f"- Замена букв (с заменой − без): {diff:+.1f} [{low:+.1f}…{high:+.1f}]"
    )
    return "\n".join(lines + per_style + curve + gaps)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--readme", action="store_true")
    args = parser.parse_args()
    text = tables()
    if not args.readme:
        print(text)
        return
    readme = Path("README.md")
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    body = readme.read_text(encoding="utf-8")
    head, rest = body.split(start)
    tail = rest.split(end)[1]
    readme.write_text(f"{head}{start}\n{text}\n{end}{tail}", encoding="utf-8")


if __name__ == "__main__":
    main()
