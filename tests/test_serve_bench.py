import json

from kz_support_lora.serve_bench import latency_summary, structural_tag
from kz_support_lora.tools import TOOL_NAMES


def test_structural_tag_covers_every_tool():
    tag = structural_tag()
    json.dumps(tag)
    body = tag["format"]["tags"][0]
    assert body["begin"] == {"type": "token", "token": "<tool_call>"}
    prefixes = [c["elements"][0]["value"] for c in body["content"]["elements"]]
    # тот же формат, на котором модель училась: имя, затем аргументы
    assert prefixes == [f'\n{{"name": "{n}", "arguments": ' for n in TOOL_NAMES]


def test_latency_summary():
    summary = latency_summary([float(i) for i in range(1, 101)])
    assert summary == {"p50_s": 50.5, "p95_s": 95.05}
