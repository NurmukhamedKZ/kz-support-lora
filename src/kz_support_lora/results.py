"""Таблицы результатов для README из сохранённых ответов моделей.

uv run python -m kz_support_lora.results            # печать
uv run python -m kz_support_lora.results --readme   # заменить блок в README.md
"""

import argparse
import json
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

# Цены на 2026-12-04. T4: g4dn.xlarge on-demand, us-east-1 (сторонние агрегаторы).
T4_USD_PER_HOUR = 0.526
# Claude Sonnet 5.5, $ за 1M токенов: вход, чтение из кэша, выход.
CLAUDE_INPUT, CLAUDE_CACHED, CLAUDE_OUTPUT = 2.0, 0.1, 10.0
# Оценка по токенизатору Qwen на запросах теста (не счётчик Anthropic): весь вход,
# его постоянная часть (правила, прайс, схемы), выход.
CLAUDE_TOKENS, CLAUDE_STATIC_TOKENS, CLAUDE_OUTPUT_TOKENS = 3416, 3259, 62
VLLM_DIR = Path("results/vllm/vllm")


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


def costs_per_1000(mean_seconds: float, batch_rps: float) -> dict[str, float]:
    """$ за 1000 запросов: свой T4 (две загрузки) и Claude (без кэша и с кэшем)."""
    claude_output = CLAUDE_OUTPUT_TOKENS * CLAUDE_OUTPUT
    dynamic = CLAUDE_TOKENS - CLAUDE_STATIC_TOKENS
    return {
        "t4_batched": 1000 / batch_rps / 3600 * T4_USD_PER_HOUR,
        "t4_one_by_one": 1000 * mean_seconds / 3600 * T4_USD_PER_HOUR,
        "claude": 1000 * (CLAUDE_TOKENS * CLAUDE_INPUT + claude_output) / 1e6,
        "claude_cached": 1000
        * (
            CLAUDE_STATIC_TOKENS * CLAUDE_CACHED
            + dynamic * CLAUDE_INPUT
            + claude_output
        )
        / 1e6,
    }


def break_even_note(monthly: float, api_per_1000: float) -> str:
    """При каком числе запросов в месяц свой сервер дешевле API."""
    thousands = monthly / api_per_1000
    return (
        f"Свой сервер с T4 стоит около ${monthly:.0f} в месяц независимо от нагрузки: "
        "он окупается против Claude с кэшем только примерно от "
        f"{thousands:.0f} тыс. запросов в месяц."
    )


def serving() -> list[str]:
    """Задержка, пропускная способность, constrained decoding и цена."""
    if not (VLLM_DIR / "bench_plain.json").exists():
        return []
    lines = [
        "",
        "Обученная Qwen3-4B на vLLM (одна T4, float16, адаптер влит в веса):",
        "",
        "| Режим | Exact match | валидный вызов | p50, с | p95, с | запросов/с |",
        "|---|---|---|---|---|---|",
    ]
    for mode, label in (
        ("plain", "без ограничений"),
        ("constrained", "constrained decoding"),
    ):
        bench = json.loads((VLLM_DIR / f"bench_{mode}.json").read_text())
        total = report(str(VLLM_DIR / f"answers_{mode}.jsonl"))[0]["all"]
        lines.append(
            f"| {label} | {cell(total, 'exact_match')} | "
            f"{pct(total['metrics']['valid_call_rate'])} | {bench['p50_s']:.1f} | "
            f"{bench['p95_s']:.1f} | {bench['batch_requests_per_s']:.1f} |"
        )
    plain = json.loads((VLLM_DIR / "bench_plain.json").read_text())
    mean = statistics.mean(
        r["seconds"] for r in read_jsonl(VLLM_DIR / "answers_plain.jsonl")
    )
    cost = costs_per_1000(mean, plain["batch_requests_per_s"])
    monthly = T4_USD_PER_HOUR * 730
    lines += [
        "",
        "Цена за 1000 запросов:",
        "",
        "| Вариант | $ |",
        "|---|---|",
        f"| Свой T4, запросы пачкой (полная загрузка) | {cost['t4_batched']:.3f} |",
        f"| Свой T4, запросы по одному | {cost['t4_one_by_one']:.2f} |",
        f"| Claude Sonnet 5.5, без кэша промпта | {cost['claude']:.2f} |",
        f"| Claude Sonnet 5.5, с кэшем постоянной части | {cost['claude_cached']:.2f} |",
        "",
        break_even_note(monthly, cost["claude_cached"]),
    ]
    return lines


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
    return "\n".join(lines + per_style + curve + gaps + serving())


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
