import pytest

from kz_support_lora.metrics import aggregate, bootstrap, field_f1, report, score
from kz_support_lora.normalization import canonicalize

PAGES = {
    "kind": "pages",
    "source_lang": "kk",
    "target_lang": "en",
    "volume": 2,
    "complexity": "simple",
}
PASSPORT = {
    "kind": "document",
    "document": "passport",
    "count": 2,
    "source_lang": "ru",
    "target_lang": "en",
}


def call(name, **arguments):
    return {"name": name, "arguments": arguments}


def quote(*items, **extra):
    return call("calculate_quote", items=list(items), **extra)


ORDER = call(
    "create_order",
    title="Диплом",
    source_lang="kk",
    target_lang="en",
    file_indexes=[1, 2],
    brief="Диплом на английский",
)


def with_args(base, **changes):
    return {"name": base["name"], "arguments": {**base["arguments"], **changes}}


def exact(gold, *pred):
    return score(gold, list(pred), [1, 2])["exact"]


def test_canonicalize_defaults_and_languages():
    result = canonicalize(quote({**PAGES, "source_lang": " Казахский "}))
    assert result["arguments"] == {
        "items": [PAGES],
        "urgency": "none",
        "notary_count": 0,
        "apostille_count": 0,
        "poor_scan": False,
    }


def test_canonicalize_leaves_update_order_and_broken_arguments():
    update = call("update_order", deadline="2026-12-05", brief=None)
    assert canonicalize(update)["arguments"] == {"deadline": "2026-12-05"}
    broken = {"name": "calculate_quote", "arguments": '{"items": ['}
    assert canonicalize(broken) == broken


@pytest.mark.parametrize(
    ("gold", "pred"),
    [
        (quote(PAGES), quote(PAGES, urgency="none", notary_count=0)),
        (quote(PAGES), quote({**PAGES, "source_lang": "kazakh"})),
        (quote(PAGES, PASSPORT), quote(PASSPORT, PAGES)),
        (quote(PASSPORT), quote({**PASSPORT, "count": 1}, {**PASSPORT, "count": 1})),
        (ORDER, with_args(ORDER, file_indexes=[2, 1], title="Другое название")),
        (None, None),
    ],
)
def test_exact_match_accepts(gold, pred):
    assert exact(gold, *([pred] if pred else []))


@pytest.mark.parametrize(
    ("gold", "pred"),
    [
        (quote(PAGES), [quote({**PAGES, "volume": 3})]),
        (quote(PAGES), [quote({**PAGES, "volume": "2"})]),
        (quote(PAGES), [quote(PAGES, notary_count=1)]),
        (quote(PAGES, notary_count=1), [quote(PAGES, notary_count=True)]),
        (quote(PAGES), [quote(PAGES), quote(PAGES)]),
        (quote(PAGES), []),
        (None, [call("get_price_list")]),
        (call("get_price_list"), [call("get_order_status")]),
        (ORDER, [with_args(ORDER, brief=" ")]),
        (ORDER, [with_args(ORDER, file_indexes=[1])]),
        (
            call("update_order", deadline="2026-12-05"),
            [call("update_order", deadline="2026-12-05", target_lang="en")],
        ),
    ],
)
def test_exact_match_rejects(gold, pred):
    assert not exact(gold, *pred)


@pytest.mark.parametrize(
    ("written", "same"),
    [("Erlan", True), (" yerlan ", True), ("ерлан", True), ("Ерлен", False)],
)
def test_client_name_spellings(written, same):
    gold = with_args(ORDER, client_name="Ерлан")
    assert exact(gold, with_args(ORDER, client_name=written)) is same


def test_valid_is_checked_on_raw_answer():
    row = score(quote(PAGES), [quote({**PAGES, "source_lang": "kazakh"})], [])
    assert row["exact"] and row["valid"] is False
    assert score(None, [], [])["valid"] is None


@pytest.mark.parametrize(
    ("pred", "invented"),
    [
        (ORDER, False),
        (with_args(ORDER, file_indexes=[1, 3]), True),
        (with_args(ORDER, deadline="2026-12-05"), True),
        (with_args(ORDER, source_lang="ru"), False),
    ],
)
def test_invented(pred, invented):
    assert score(ORDER, [pred], [1, 2])["invented"] is invented


def test_aggregate_by_hand():
    rows = [
        # верно: 1 единица из 1
        score(quote(PAGES), [quote(PAGES)], []),
        # верный инструмент, 1 из 2 единиц (позиция верна, нотариус пропущен)
        score(quote(PAGES, notary_count=1), [quote(PAGES)], []),
        # вызова не было, а нужен: 1 эталонная единица потеряна
        score(quote(PAGES), [], []),
        # верный «нет вызова»
        score(None, [], []),
    ]
    metrics = aggregate(rows)
    assert metrics["exact_match"] == 0.5
    assert metrics["tool_accuracy"] == 0.75
    # calculate_quote: 2*2/(2+3) = 0.8; no_call: 2*1/(2+1) = 2/3
    assert metrics["tool_macro_f1"] == pytest.approx((0.8 + 2 / 3) / 2)
    # совпало 2, предсказано 2, в эталоне 4
    assert metrics["argument_f1"] == pytest.approx(2 * 2 / (2 + 4))
    assert metrics["valid_call_rate"] == 1
    assert metrics["invented_rate"] == 0
    assert field_f1(rows)["calculate_quote.notary_count"] == {"f1": 0, "n": 1}


def test_wrong_tool_matches_no_arguments():
    row = score(
        call("update_order", deadline="2026-12-05"),
        [with_args(ORDER, deadline="2026-12-05")],
        [1, 2],
    )
    assert not row["matched"]


def test_bootstrap_and_report():
    good = score(quote(PAGES), [quote(PAGES)], [])
    bad = score(quote(PAGES), [], [])
    low, high = bootstrap([good, bad] * 50)["exact_match"]
    assert 0.35 < low < 0.5 < high < 0.65
    assert bootstrap([bad])["valid_call_rate"] is None

    example = {"gold": None, "pred": [], "files": [], "style": "ru"}
    result = report([example, {**example, "style": "kk"}], resamples=10)
    assert {name: group["n"] for name, group in result.items()} == {
        "all": 2,
        "ru": 1,
        "kk": 1,
    }
