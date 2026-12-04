"""Обученная модель на vLLM: задержка, пропускная способность, constrained decoding.

    python -m kz_support_lora.serve_bench merge --model M --adapter DIR --out merged
    python -m kz_support_lora.serve_bench bench --model merged --test T --out DIR [--constrained]

Задержка: запросы по одному (как один клиент на свободном сервере), время без
HTTP. Пропускная способность: все запросы сразу (continuous batching).
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from kz_support_lora.infer import MAX_NEW_TOKENS, read_jsonl, render_prompt
from kz_support_lora.tools import TOOLS

WARMUP = 5


def structural_tag() -> dict:
    """Формат XGrammar: текст свободен, а после токена `<tool_call>` — ровно один
    вызов по схеме одного из инструментов.

    Триггер по токену, а не по тексту: у Qwen3 `<tool_call>` — отдельный токен.
    """
    calls = [
        {
            "type": "sequence",
            "elements": [
                {
                    "type": "const_string",
                    "value": f'\n{{"name": "{t["function"]["name"]}", "arguments": ',
                },
                {"type": "json_schema", "json_schema": t["function"]["parameters"]},
                {"type": "const_string", "value": "}\n"},
            ],
        }
        for t in TOOLS
    ]
    return {
        "type": "structural_tag",
        "format": {
            "type": "token_triggered_tags",
            "trigger_tokens": ["<tool_call>"],
            "tags": [
                {
                    "type": "tag",
                    "begin": {"type": "token", "token": "<tool_call>"},
                    "content": {"type": "or", "elements": calls},
                    "end": {"type": "token", "token": "</tool_call>"},
                }
            ],
            "stop_after_first": True,
        },
    }


def latency_summary(seconds: list[float]) -> dict:
    cuts = statistics.quantiles(seconds, n=100, method="inclusive")
    return {"p50_s": round(cuts[49], 3), "p95_s": round(cuts[94], 3)}


def merge(model_name: str, adapter: str, out: str) -> None:
    """Вливает адаптер в веса fp16: vLLM раздаёт обычную модель."""
    import peft
    import torch
    import transformers

    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float16
    )
    model = peft.PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(out)
    transformers.AutoTokenizer.from_pretrained(model_name).save_pretrained(out)


def bench(model: str, test: Path, out: Path, constrained: bool, limit: int | None):
    import transformers
    import vllm
    from vllm.sampling_params import StructuredOutputsParams

    examples = read_jsonl(test)[:limit]
    tokenizer = transformers.AutoTokenizer.from_pretrained(model)
    prompts = [
        {
            "prompt_token_ids": render_prompt(tokenizer, e["messages"], compact=True)[
                "input_ids"
            ]
        }
        for e in examples
    ]
    extra = {}
    if constrained:
        extra["structured_outputs"] = StructuredOutputsParams(
            structural_tag=json.dumps(structural_tag())
        )
    params = vllm.SamplingParams(temperature=0, max_tokens=MAX_NEW_TOKENS, **extra)
    llm = vllm.LLM(
        model=model,
        dtype="float16",  # T4 не поддерживает bfloat16
        max_model_len=2048,
        gpu_memory_utilization=0.9,
    )
    llm.generate(prompts[:WARMUP], params, use_tqdm=False)  # прогрев не засекаем

    rows, seconds, tokens = [], [], []
    for example, prompt in zip(examples, prompts, strict=True):
        started = time.perf_counter()
        output = llm.generate([prompt], params, use_tqdm=False)[0].outputs[0]
        seconds.append(time.perf_counter() - started)
        tokens.append(len(output.token_ids))
        rows.append(
            {
                "id": example["id"],
                "format": "hermes",
                "raw": output.text,
                "seconds": round(seconds[-1], 3),
            }
        )
    started = time.perf_counter()
    llm.generate(prompts, params, use_tqdm=False)
    batch_seconds = time.perf_counter() - started

    name = "constrained" if constrained else "plain"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"answers_{name}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    summary = {
        "mode": name,
        "n": len(rows),
        **latency_summary(seconds),
        "batch_requests_per_s": round(len(rows) / batch_seconds, 2),
        "input_tokens_median": statistics.median(
            len(p["prompt_token_ids"]) for p in prompts
        ),
        "output_tokens_mean": round(statistics.mean(tokens), 1),
        "vllm": vllm.__version__,
    }
    (out / f"bench_{name}.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8"
    )
    print("BENCH", json.dumps(summary), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["merge", "bench"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--test", type=Path)
    parser.add_argument("--out", required=True)
    parser.add_argument("--constrained", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.command == "merge":
        merge(args.model, args.adapter, args.out)
    else:
        bench(args.model, args.test, Path(args.out), args.constrained, args.limit)


if __name__ == "__main__":
    main()
