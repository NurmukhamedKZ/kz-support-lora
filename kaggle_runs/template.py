"""Обучение Qwen3-4B (QLoRA, Unsloth, короткий вход) и замер на Kaggle (T4).

    python kaggle_runs/make.py <name> [--model M] [--train FILE] [--limit N]
    kaggle kernels push -p kaggle_runs/<name> --accelerator NvidiaTeslaT4
    kaggle kernels output <user>/kz-support-lora-<name> -p results/<name>

Порядок: проверочный прогон (самые длинные примеры, 3 шага, замер 2 примеров) →
полное обучение → замер адаптера на всём тесте. Сбой проверки останавливает всё
до долгого обучения.
"""

import os
import subprocess
import sys

CONFIG = __CONFIG__  # noqa: F821 (подставляет make.py)
NAME, MODEL = CONFIG["name"], CONFIG["model"]
TRAIN_FILE, LIMIT, EPOCHS = CONFIG["train"], CONFIG["limit"], CONFIG["epochs"]
OUT = f"/kaggle/working/{NAME}"
TEST = "data/synth/test.jsonl"


def run(*args: str) -> None:
    subprocess.run([sys.executable, *args], check=True)


subprocess.run(
    ["git", "clone", "--depth", "1", "https://github.com/NurmukhamedKZ/kz-support-lora", "/tmp/repo"],
    check=True,
)
os.chdir("/tmp/repo")
subprocess.run(["git", "log", "--oneline", "-1"], check=True)
run("-m", "pip", "install", "-q", "unsloth", "mlflow", "jsonschema", "rapidfuzz")
os.environ["PYTHONPATH"] = "src"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["MLFLOW_TRACKING_URI"] = "sqlite:////kaggle/working/mlflow.db"
os.environ["MLFLOW_EXPERIMENT_NAME"] = "kz-support-lora"

run("-m", "kz_support_lora.train_data", "build")
run("-m", "kz_support_lora.train_data", "filter")

train = ["-m", "kz_support_lora.train", "--model", MODEL, "--train", f"data/train/{TRAIN_FILE}.jsonl", "--valid", "data/train/valid.jsonl"]
infer = ["-m", "kz_support_lora.infer", "--model", MODEL, "--test", TEST, "--prompt", "compact"]

# 1. Проверка: сохранение адаптера, загрузка в transformers, генерация.
run(*train, "--out", "/tmp/smoke", "--smoke", "--limit", "32", "--max-steps", "3", "--accum", "1")
run(*infer, "--adapter", "/tmp/smoke/adapter", "--out", "/tmp/smoke_answers.jsonl", "--limit", "2")

# 2. Обучение и замер.
limit = ["--limit", str(LIMIT)] if LIMIT else []
run(*train, "--out", OUT, "--mlflow", "--epochs", str(EPOCHS), *limit)
out = f"{OUT}/answers.jsonl"
run(*infer, "--adapter", f"{OUT}/adapter", "--out", out)
run("-m", "kz_support_lora.evaluate", out, "--test", TEST)
subprocess.run(["rm", "-rf", f"{OUT}/trainer"], check=True)
