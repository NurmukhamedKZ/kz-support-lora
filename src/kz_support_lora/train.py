"""QLoRA-обучение (TRL SFTTrainer + PEFT) под один следующий шаг агента.

    python -m kz_support_lora.train --model Qwen/Qwen3-4B-Instruct-2507 \\
        --train data/train/train.jsonl --valid data/train/valid.jsonl --out runs/main

Loss считается только по ответу модели: токены промпта получают метку -100.
Результат: `<out>/adapter` — лучший по валидационному loss.
"""

import argparse
import json
import random
from pathlib import Path

from kz_support_lora.infer import read_jsonl, render_prompt

MAX_LENGTH = 4096


def completion_text(message: dict, eos: str) -> str:
    """Ответ модели в родном формате Qwen: вызов в `<tool_call>` или текст."""
    if "tool_calls" in message:
        function = message["tool_calls"][0]["function"]
        call = {
            "name": function["name"],
            "arguments": json.loads(function["arguments"]),
        }
        text = f"<tool_call>\n{json.dumps(call, ensure_ascii=False)}\n</tool_call>"
    else:
        text = message["content"]
    return text + eos


def tokenize_example(tokenizer, messages: list[dict]) -> dict:
    """Промпт — как при замере; метки только на ответе (включая конец реплики)."""
    prompt = render_prompt(tokenizer, messages[:-1])["input_ids"]
    # Отдельная токенизация ответа: на стыке с промптом токены не склеиваются.
    completion = tokenizer(
        completion_text(messages[-1], tokenizer.eos_token), add_special_tokens=False
    )["input_ids"]
    return {
        "input_ids": prompt + completion,
        "labels": [-100] * len(prompt) + completion,
    }


def build_dataset(tokenizer, rows: list[dict], max_length: int = MAX_LENGTH):
    """Токенизированные примеры; слишком длинные отбрасываются (обрезка ломала бы ответ)."""
    examples = [tokenize_example(tokenizer, row["messages"]) for row in rows]
    kept = [e for e in examples if len(e["input_ids"]) <= max_length]
    if len(kept) < len(examples):
        print(f"отброшено слишком длинных: {len(examples) - len(kept)}")
    return kept


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--valid", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument(
        "--batch", type=int, default=16, help="эффективный размер батча"
    )
    parser.add_argument("--limit", type=int, help="первые N обучающих примеров")
    parser.add_argument("--valid-limit", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--eval-steps", type=int, default=40)
    parser.add_argument("--smoke", action="store_true", help="самые длинные примеры")
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()

    import datasets
    import peft
    import torch
    import transformers
    import trl

    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
    train_rows = read_jsonl(args.train)
    valid_rows = read_jsonl(args.valid)
    random.Random(0).shuffle(
        valid_rows
    )  # валидация разных стилей, а не первых карточек
    train = build_dataset(
        tokenizer, train_rows[: args.limit] if not args.smoke else train_rows
    )
    if args.smoke:
        train = sorted(train, key=lambda e: len(e["input_ids"]), reverse=True)[
            : args.limit
        ]
    valid = build_dataset(tokenizer, valid_rows[: args.valid_limit])
    longest = max(len(e["input_ids"]) for e in train)
    print(
        f"обучение {len(train)}, валидация {len(valid)}, самый длинный {longest} токенов"
    )

    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map={"": 0},
        quantization_config=transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,  # T4 не поддерживает bfloat16
        ),
    )
    model = peft.prepare_model_for_kbit_training(
        model, gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    lora = peft.LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    config = trl.SFTConfig(
        output_dir=str(args.out / "checkpoints"),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.batch,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # дробь меньше 1 означает долю шагов
        fp16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=MAX_LENGTH,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=["mlflow"] if args.mlflow else [],
        run_name=args.out.name,
        seed=0,
    )
    trainer = trl.SFTTrainer(
        model=model,
        args=config,
        train_dataset=datasets.Dataset.from_list(train),
        eval_dataset=datasets.Dataset.from_list(valid),
        processing_class=tokenizer,
        peft_config=lora,
    )
    # TRL переводит адаптеры QLoRA в bfloat16, а T4 обучает в fp16: градиенты в
    # bfloat16 ломают масштабирование ("_amp_foreach_non_finite_check... BFloat16").
    for parameter in trainer.model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    trainer.train()
    print("лучший eval_loss:", trainer.state.best_metric)
    trainer.model.save_pretrained(args.out / "adapter")
    (args.out / "trainer_state.json").write_text(
        json.dumps(trainer.state.log_history, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
