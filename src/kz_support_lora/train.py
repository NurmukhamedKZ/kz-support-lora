"""QLoRA-обучение на Unsloth под один следующий шаг агента, короткий вход.

    python -m kz_support_lora.train --model Qwen/Qwen3-4B-Instruct-2507 \\
        --train data/train/train.jsonl --valid data/train/valid.jsonl --out runs/main

Loss считается только по ответу модели: токены промпта получают метку -100.
После каждой эпохи сохраняется адаптер и считается loss на валидации; лучшая
эпоха копируется в `<out>/adapter`. Замер адаптера — `infer --prompt compact`
на обычной модели через transformers.
"""

import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path

from kz_support_lora.infer import read_jsonl, render_prompt

MAX_LENGTH = 1024  # короткий вход: самый длинный пример около 430 токенов

# Готовые 4-битные модели Unsloth с закреплённой ревизией: скачиваются за минуты,
# а не квантуются заново на каждом запуске.
BASES = {
    "Qwen/Qwen3-4B-Instruct-2507": (
        "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit",
        "f12db89cd5156e090618dded9b4367f23f8f3b33",
    ),
    "Qwen/Qwen3-1.7B": (
        "unsloth/Qwen3-1.7B-bnb-4bit",
        "d1d7781199f38692496fab70012c39598f0c858f",
    ),
}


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
    prompt = render_prompt(tokenizer, messages[:-1], compact=True)["input_ids"]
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


def pad_batch(batch: list[dict], pad_id: int) -> dict:
    """Дополнение справа до самого длинного; на дополнении метка -100 и маска 0."""
    width = max(len(e["input_ids"]) for e in batch)
    out = {"input_ids": [], "labels": [], "attention_mask": []}
    for e in batch:
        pad = width - len(e["input_ids"])
        out["input_ids"].append(e["input_ids"] + [pad_id] * pad)
        out["labels"].append(e["labels"] + [-100] * pad)
        out["attention_mask"].append([1] * len(e["input_ids"]) + [0] * pad)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(BASES))
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--valid", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--accum", type=int, default=2)
    parser.add_argument("--limit", type=int, help="первые N обучающих примеров")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--smoke", action="store_true", help="самые длинные примеры")
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()

    # unsloth импортируется до transformers: он патчит их при импорте
    import unsloth  # noqa: F401, I001
    import bitsandbytes
    import torch
    from torch.nn import functional
    import transformers
    from huggingface_hub import snapshot_download
    from unsloth import FastLanguageModel

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    # Токенизатор исходной модели: тот же, что при замере.
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
    train = build_dataset(tokenizer, read_jsonl(args.train))
    if args.smoke:
        train = sorted(train, key=lambda e: len(e["input_ids"]), reverse=True)
    train = train[: args.limit]
    valid_rows = read_jsonl(args.valid)
    random.Random(0).shuffle(valid_rows)  # валидация разных стилей
    valid = build_dataset(tokenizer, valid_rows[: 16 if args.smoke else None])
    longest = max(len(e["input_ids"]) for e in train)
    print(f"обучение {len(train)}, валидация {len(valid)}, самый длинный {longest}")

    repo, revision = BASES[args.model]
    base = snapshot_download(repo, revision=revision)
    model, _ = FastLanguageModel.from_pretrained(
        model_name=base,
        max_seq_length=MAX_LENGTH,
        dtype=torch.float16,
        load_in_4bit=True,
    )
    # В конфиге 4-битной модели вычисления в bfloat16: T4 его эмулирует (в разы
    # медленнее). Принудительно fp16 на каждом 4-битном слое.
    for module in model.modules():
        if isinstance(module, bitsandbytes.nn.Linear4bit):
            module.compute_dtype = torch.float16
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0,  # с нулём работает быстрый путь Unsloth
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=0,
    )
    model.print_trainable_parameters()

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    def collate(batch):
        return {k: torch.tensor(v) for k, v in pad_batch(batch, pad_id).items()}

    @torch.no_grad()
    def valid_loss() -> float:
        """loss по токенам ответа; trainer.evaluate у Unsloth loss не возвращает."""
        os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
        model.eval()
        total, count = 0.0, 0
        try:
            for start in range(0, len(valid), 4):
                batch = {
                    k: v.cuda() for k, v in collate(valid[start : start + 4]).items()
                }
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                    ).logits
                labels = batch["labels"][:, 1:]
                total += functional.cross_entropy(
                    logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                    labels.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                ).item()
                count += int((labels != -100).sum())
        finally:
            os.environ["UNSLOTH_RETURN_LOGITS"] = "0"
            model.train()
            torch.cuda.empty_cache()
        return total / count

    history: list[dict] = []

    class EpochEnd(transformers.TrainerCallback):
        def on_epoch_end(self, targs, state, control, **kwargs):
            epoch = round(state.epoch or 0)
            model.save_pretrained(str(args.out / f"adapter_epoch{epoch}"))
            row = {
                "epoch": epoch,
                "step": state.global_step,
                "valid_loss": valid_loss(),
            }
            history.append(row)
            print("EPOCH_EVAL", json.dumps(row), flush=True)
            if args.mlflow:
                import mlflow

                mlflow.log_metric(
                    "valid_loss", row["valid_loss"], step=state.global_step
                )

    targs = transformers.TrainingArguments(
        output_dir=str(args.out / "trainer"),
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=args.accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # дробь меньше 1 означает долю шагов
        max_grad_norm=0.3,
        optim="paged_adamw_8bit",
        fp16=True,
        bf16=False,
        logging_steps=5,
        save_strategy="no",
        eval_strategy="no",
        report_to=["mlflow"] if args.mlflow else "none",
        run_name=args.out.name,
        remove_unused_columns=False,
        seed=0,
        data_seed=0,
        dataloader_num_workers=0,
    )
    trainer = transformers.Trainer(
        model=model,
        args=targs,
        train_dataset=train,
        data_collator=collate,
        callbacks=[EpochEnd()],
    )
    started = time.perf_counter()
    trainer.train()
    seconds = time.perf_counter() - started
    if not history:  # прерванное по max_steps обучение до конца эпохи
        history.append(
            {"epoch": 0, "step": trainer.state.global_step, "valid_loss": valid_loss()}
        )
        model.save_pretrained(str(args.out / "adapter_epoch0"))
    best = min(history, key=lambda row: row["valid_loss"])
    shutil.copytree(
        args.out / f"adapter_epoch{best['epoch']}",
        args.out / "adapter",
        dirs_exist_ok=True,
    )
    summary = {
        "best_epoch": best["epoch"],
        "history": history,
        "train_seconds": round(seconds),
        "log_history": trainer.state.log_history,
    }
    (args.out / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(
        f"лучшая эпоха {best['epoch']}, valid_loss {best['valid_loss']:.4f}, {seconds:.0f} с"
    )


if __name__ == "__main__":
    main()
