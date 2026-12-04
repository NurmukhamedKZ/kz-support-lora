import json

from kz_support_lora.serve_bench import (
    grammar_parameters,
    latency_summary,
    structural_tag,
)
from kz_support_lora.tools import TOOL_NAMES, TOOLS


def test_structural_tag_covers_every_tool():
    tag = structural_tag(11, 12)
    json.dumps(tag)
    body = tag["format"]["tags"][0]
    assert body["begin"] == {"type": "token", "token": 11}
    assert body["end"] == {"type": "token", "token": 12}
    prefixes = [c["elements"][0]["value"] for c in body["content"]["elements"]]
    # тот же формат, на котором модель училась: имя, затем аргументы
    assert prefixes == [f'\n{{"name": "{n}", "arguments": ' for n in TOOL_NAMES]


def test_grammar_parameters_only_reorder_properties():
    for tool in TOOLS:
        original = tool["function"]["parameters"]
        # == у словарей не зависит от порядка ключей: меняется только порядок
        assert grammar_parameters(tool) == original
    quote = next(t for t in TOOLS if t["function"]["name"] == "calculate_quote")
    assert list(grammar_parameters(quote)["properties"])[-1] == "items"


def test_latency_summary():
    summary = latency_summary([float(i) for i in range(1, 101)])
    assert summary == {"p50_s": 50.5, "p95_s": 95.05}
