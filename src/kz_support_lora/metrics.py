"""Метрики одного следующего шага агента (SPEC «Метрики», «Решения по метрикам»).

Пример: `{"gold": вызов | None, "pred": [вызовы], "files": [номера], "style": str}`.
Вызов — `{"name", "arguments"}`. Пустой `pred` — модель ответила текстом.
Сломанный вызов парсер передаёт как есть (`arguments` — сырая строка).
"""

import json
import random
from collections import Counter

from kz_support_lora.normalization import DEFAULTS, canonicalize
from kz_support_lora.tools import TOOL_NAMES, validate_call

NO_CALL = "no_call"
MULTIPLE = "multiple"
CLASSES = [*TOOL_NAMES, NO_CALL]

_FREE_TEXT = ("title", "brief")
_OPTIONAL = (
    "deadline",
    "client_name",
    "volume",
    "volume_unit",
    "urgency",
    "notary_count",
    "apostille_count",
    "poor_scan",
)


def _dump(value) -> str:
    # Сравниваем JSON-строки: в Python 1 == True == 1.0, а типы мы не исправляем.
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _merge_items(items: list) -> list[str]:
    """Позиции, различающиеся только объёмом или числом копий, складываются."""
    totals: Counter = Counter()
    rest = []
    for item in items:
        if isinstance(item, dict):
            amount = "count" if item.get("kind") == "document" else "volume"
            if type(item.get(amount)) is int:
                key = _dump({k: v for k, v in item.items() if k != amount})
                totals[key, amount] += item[amount]
                continue
        rest.append(_dump(item))
    return rest + [
        _dump({**json.loads(key), amount: total})
        for (key, amount), total in totals.items()
    ]


def _units(call: dict) -> Counter:
    """Вызов → мультимножество (инструмент, поле, значение) для сравнения.

    Позиция `items` и номер файла — отдельные единицы. Значения по умолчанию не
    считаются: иначе F1 растёт за счёт полей, которые модель просто не трогала.
    """
    call = canonicalize(call)
    name, arguments = call["name"], call["arguments"]
    if not isinstance(arguments, dict):
        return Counter([(name, "arguments", _dump(arguments))])
    defaults = DEFAULTS.get(name, {})
    units: Counter = Counter()
    for field, value in arguments.items():
        if field in defaults and _dump(value) == _dump(defaults[field]):
            continue
        if field in _FREE_TEXT and isinstance(value, str):
            values = ["filled" if value.strip() else "empty"]
        elif field == "items" and isinstance(value, list):
            values = _merge_items(value)
        elif field == "file_indexes" and isinstance(value, list):
            values = [_dump(index) for index in value]
        else:
            values = [_dump(value)]
        units.update((name, field, v) for v in values)
    return units


def _filled_optional(call: dict | None) -> set[str]:
    if call is None or not isinstance(call["arguments"], dict):
        return set()
    return {
        field
        for field, value in call["arguments"].items()
        if field in _OPTIONAL and value not in (None, "none", 0, False)
    }


def _is_invented(call: dict, gold: dict | None, files: list[int]) -> bool:
    arguments = call["arguments"]
    if not isinstance(arguments, dict):
        return False
    indexes = arguments.get("file_indexes")
    if isinstance(indexes, list) and any(i not in files for i in indexes):
        return True
    return bool(_filled_optional(call) - _filled_optional(gold))


def score(gold: dict | None, pred: list[dict], files: list[int]) -> dict:
    """Оценка одного примера. `valid` и `invented` — None, если вызова не было."""
    gold_label = gold["name"] if gold else NO_CALL
    if not pred:
        pred_label = NO_CALL
    elif len(pred) == 1:
        pred_label = pred[0]["name"]
    else:
        pred_label = MULTIPLE
    gold_units = _units(gold) if gold else Counter()
    pred_units = sum((_units(call) for call in pred), Counter())
    # Имя инструмента входит в единицу: при неверном инструменте совпадений нет.
    matched = Counter() if pred_label == MULTIPLE else gold_units & pred_units
    return {
        "gold": gold_label,
        "pred": pred_label,
        "exact": pred_label == gold_label and pred_units == gold_units,
        "gold_units": gold_units,
        "pred_units": pred_units,
        "matched": matched,
        "valid": all(not validate_call(c["name"], c["arguments"]) for c in pred)
        if pred
        else None,
        "invented": any(_is_invented(c, gold, files) for c in pred) if pred else None,
    }


def _f1(matched: int, predicted: int, expected: int) -> float | None:
    total = predicted + expected
    return 2 * matched / total if total else None


def _mean(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def aggregate(rows: list[dict]) -> dict:
    """Метрики по списку результатов `score`. None — считать не по чему."""
    gold = Counter(r["gold"] for r in rows)
    pred = Counter(r["pred"] for r in rows)
    hits = Counter(r["gold"] for r in rows if r["gold"] == r["pred"])
    # ponytail: класс, которого нет ни в ответах, ни в эталоне среза, не усредняется
    class_f1 = [_f1(hits[c], pred[c], gold[c]) for c in CLASSES]
    return {
        "exact_match": _mean([r["exact"] for r in rows]),
        "tool_accuracy": _mean([r["gold"] == r["pred"] for r in rows]),
        "tool_macro_f1": _mean(class_f1),
        "argument_f1": _f1(
            sum(r["matched"].total() for r in rows),
            sum(r["pred_units"].total() for r in rows),
            sum(r["gold_units"].total() for r in rows),
        ),
        "valid_call_rate": _mean([r["valid"] for r in rows]),
        "invented_rate": _mean([r["invented"] for r in rows]),
    }


def field_f1(rows: list[dict]) -> dict[str, dict]:
    """F1 и число эталонных значений по каждому полю каждого инструмента."""
    counts = {}
    for key in ("matched", "pred_units", "gold_units"):
        counts[key] = Counter()
        for row in rows:
            for (name, field, _), n in row[key].items():
                counts[key][f"{name}.{field}"] += n
    matched, pred, gold = counts.values()
    return {
        field: {"f1": _f1(matched[field], pred[field], gold[field]), "n": gold[field]}
        for field in sorted(gold | pred)
    }


def bootstrap(rows: list[dict], resamples: int = 2000, seed: int = 0) -> dict:
    """95% перцентильный интервал каждой метрики: примеры выбираются с возвращением."""
    rng = random.Random(seed)
    samples = [aggregate(rng.choices(rows, k=len(rows))) for _ in range(resamples)]
    intervals = {}
    for metric in samples[0]:
        values = sorted(s[metric] for s in samples if s[metric] is not None)
        intervals[metric] = (
            (
                values[round(0.025 * (len(values) - 1))],
                values[round(0.975 * (len(values) - 1))],
            )
            if values
            else None
        )
    return intervals


def report(examples: list[dict], resamples: int = 2000) -> dict:
    """Метрики с интервалами по всему тесту (`all`) и по каждому стилю."""
    rows = [score(e["gold"], e["pred"], e["files"]) for e in examples]
    groups = {"all": rows}
    for example, row in zip(examples, rows):
        groups.setdefault(example["style"], []).append(row)
    return {
        name: {
            "n": len(group),
            "calls": sum(r["pred"] != NO_CALL for r in group),
            "metrics": aggregate(group),
            "intervals": bootstrap(group, resamples),
            "fields": field_f1(group),
        }
        for name, group in groups.items()
    }
