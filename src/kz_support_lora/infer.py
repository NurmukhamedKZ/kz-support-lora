"""Прогон модели по тесту. Пишет сырые ответы; разбор и метрики — в evaluate.

    python -m kz_support_lora.infer --model Qwen/Qwen3-4B-Instruct-2507 \\
        --test data/live/test.jsonl --out results/qwen4b.jsonl [--adapter DIR] [--fewshot]
    python -m kz_support_lora.infer --model claude --test … --out …

Прерванный прогон продолжается той же командой.
"""

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

from kz_support_lora.tools import TOOLS

FEWSHOT_PATH = Path("data/fewshot.json")
CLAUDE_MODEL = "sonnet"
MAX_NEW_TOKENS = 512


def read_jsonl(path: Path) -> list[dict]:
    """Строки jsonl; недописанная при обрыве сессии строка пропускается."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"пропущена битая строка в {path}")
    return rows


def transcript(messages: list[dict]) -> str:
    """Переписка без системного промпта — обычным текстом."""
    lines = []
    for message in messages:
        if "tool_calls" in message:
            for call in message["tool_calls"]:
                f = call["function"]
                lines.append(f"агент вызвал {f['name']} {f['arguments']}")
        else:
            speaker = {
                "user": "клиент",
                "assistant": "агент",
                "tool": "результат инструмента",
            }[message["role"]]
            lines.append(f"{speaker}: {message['content']}")
    return "\n".join(lines)


def fewshot_block(examples: list[dict]) -> str:
    blocks = []
    for number, example in enumerate(examples, start=1):
        context = example["messages"][0]["content"].rsplit("\n\n", 1)[1]
        gold = example["gold"]
        answer = (
            f"<tool_call>\n{json.dumps(gold, ensure_ascii=False)}\n</tool_call>"
            if gold
            else "На какой язык нужно перевести?"
        )
        blocks.append(
            f"Пример {number}\n{context}\n{transcript(example['messages'][1:])}\n"
            f"Правильный ответ:\n{answer}"
        )
    return "\n\n".join(["Примеры:", *blocks, "Конец примеров."])


def with_fewshot(messages: list[dict], block: str) -> list[dict]:
    # Примеры идут перед правилами, чтобы контекст клиента остался в конце.
    system = {"role": "system", "content": f"{block}\n\n{messages[0]['content']}"}
    return [system, *messages[1:]]


def claude_command(system: str) -> list[str]:
    # Изоляция: без CLAUDE.md, настроек, плагинов, хуков, MCP и инструментов.
    # Настоящую сегодняшнюю дату CLI всё равно добавляет (ограничение в README).
    return [
        "claude",
        "-p",
        "--safe-mode",
        "--setting-sources",
        "",
        "--tools",
        "",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--model",
        CLAUDE_MODEL,
        "--output-format",
        "json",
        "--system-prompt",
        system,
    ]


def claude_call(system: str, prompt: str) -> dict:
    """Один изолированный вызов `claude -p`: `{"raw", "model_ids"}`."""
    # Пустая папка: модель не должна видеть репозиторий с правильными ответами.
    with tempfile.TemporaryDirectory() as empty:
        done = subprocess.run(
            claude_command(system),
            input=prompt,
            capture_output=True,
            text=True,
            cwd=empty,
            check=False,
            timeout=600,
        )
    if done.returncode:
        raise RuntimeError(f"claude: {done.stderr or done.stdout}")
    answer = json.loads(done.stdout)
    if answer.get("is_error"):
        raise RuntimeError(f"claude: {answer.get('result')}")
    return {"raw": answer["result"], "model_ids": sorted(answer.get("modelUsage", {}))}


def claude_generate(messages: list[dict]) -> dict:
    schemas = json.dumps([t["function"] for t in TOOLS], ensure_ascii=False)
    system = (
        f"{messages[0]['content']}\n\nИнструменты (JSON Schema):\n{schemas}\n\n"
        'Если нужен инструмент, ответь только JSON {"name": …, "arguments": {…}} без '
        "пояснений. Если не нужен — ответь клиенту обычным текстом."
    )
    return claude_call(system, f"{transcript(messages[1:])}\n\nСделай следующий шаг.")


COMPACT_HEADER = (
    "Менеджер бюро переводов. Один следующий шаг: вызови инструмент или ответь текстом."
)


def compact_messages(messages: list[dict]) -> list[dict]:
    """Короткий вход для обученной модели: только контекст клиента и переписка.

    Правила, прайс и схемы одинаковы во всех примерах, модель выучивает их из
    данных (SPEC «Короткий вход»). Контекст — последний блок системного промпта.
    """
    context = messages[0]["content"].rsplit("\n\n", 1)[1]
    return [
        {"role": "system", "content": f"{COMPACT_HEADER}\n{context}"},
        *messages[1:],
    ]


def render_prompt(tokenizer, messages: list[dict], compact: bool = False, **kwargs):
    """Токены промпта по шаблону модели. Единственное место: обучение и замер
    обязаны видеть одинаковый промпт."""
    if compact:
        messages, kwargs["tools"] = compact_messages(messages), None
    else:
        kwargs["tools"] = TOOLS
    return tokenizer.apply_chat_template(
        _dict_arguments(messages),
        add_generation_prompt=True,
        return_dict=True,
        enable_thinking=False,  # Qwen3-1.7B иначе пишет рассуждения
        # Llama иначе вклеит инструменты в первое сообщение, даже если оно агента
        tools_in_user_message=False,
        **kwargs,
    )


def hf_generator(model_name: str, adapter: str | None, compact: bool = False):
    """transformers в 4 битах (NF4). Библиотеки GPU ставятся только в Colab."""
    import torch
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        quantization_config=transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        ),
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    def generate(messages: list[dict]) -> dict:
        inputs = render_prompt(
            tokenizer, messages, compact=compact, return_tensors="pt"
        ).to(model.device)
        output = model.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False
        )
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        return {
            "raw": tokenizer.decode(new_tokens, skip_special_tokens=True),
            "transformers": transformers.__version__,
        }

    return generate


def _dict_arguments(messages: list[dict]) -> list[dict]:
    """Шаблоны моделей ждут arguments словарём, а не JSON-строкой."""
    result = []
    for message in messages:
        if "tool_calls" in message:
            calls = [
                {
                    **c,
                    "function": {
                        **c["function"],
                        "arguments": json.loads(c["function"]["arguments"]),
                    },
                }
                for c in message["tool_calls"]
            ]
            message = {**message, "tool_calls": calls}
        result.append(message)
    return result


def output_format(model_name: str) -> str:
    if model_name == "claude":
        return "claude"
    return "llama" if "llama" in model_name.lower() else "hermes"


def run(examples: list[dict], out: Path, generate, tag: dict, block: str = "") -> None:
    done = read_jsonl(out)
    if any({k: row.get(k) for k in tag} != tag for row in done):
        raise SystemExit(f"{out} записан с другими настройками, укажите другой файл")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done),
        encoding="utf-8",
    )
    seen = {row["id"] for row in done}
    with out.open("a", encoding="utf-8") as f:
        for example in examples:
            if example["id"] in seen:
                continue
            messages = example["messages"]
            if block:
                messages = with_fewshot(messages, block)
            started = time.perf_counter()
            answer = generate(messages)
            row = {
                "id": example["id"],
                **tag,
                **answer,
                "seconds": round(time.perf_counter() - started, 3),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            seen.add(example["id"])
            print(f"{len(seen)} {example['id']} {row['seconds']} с", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--fewshot", action="store_true")
    parser.add_argument(
        "--prompt",
        choices=["full", "compact"],
        default="full",
        help="compact — вход обученной модели: только контекст и переписка",
    )
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    examples = read_jsonl(args.test)[: args.limit]
    if not examples:
        raise SystemExit(f"{args.test}: нет примеров")
    block = ""
    if args.fewshot:
        block = fewshot_block(json.loads(FEWSHOT_PATH.read_text(encoding="utf-8")))
    generate = (
        claude_generate
        if args.model == "claude"
        else hf_generator(args.model, args.adapter, args.prompt == "compact")
    )
    tag = {
        "model": args.model,
        "adapter": args.adapter,
        "fewshot": args.fewshot,
        "prompt": args.prompt,
        "format": output_format(args.model),
    }
    run(examples, args.out, generate, tag, block)


if __name__ == "__main__":
    main()
