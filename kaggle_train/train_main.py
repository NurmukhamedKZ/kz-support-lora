"""Обучение Qwen3-4B (QLoRA) и замер на Kaggle (T4).

    kaggle kernels push -p kaggle_train --accelerator NvidiaTeslaT4
    kaggle kernels output <user>/kz-support-lora-train -p results/train

Порядок: проверочный прогон (самые длинные примеры, 3 шага, замер 2 примеров) →
полное обучение → замер адаптера на всём тесте. Сбой проверки останавливает всё
до долгого обучения.
"""

import os
import subprocess
import sys

NAME = "qwen4b_lora"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
OUT = f"/kaggle/working/{NAME}"
TEST = "data/synth/test.jsonl"


def run(*args: str) -> None:
    subprocess.run([sys.executable, *args], check=True)


subprocess.run(
    [
        "git",
        "clone",
        "--depth",
        "1",
        "https://github.com/NurmukhamedKZ/kz-support-lora",
        "/tmp/repo",
    ],
    check=True,
)
os.chdir("/tmp/repo")
subprocess.run(["git", "log", "--oneline", "-1"], check=True)
run(
    "-m",
    "pip",
    "install",
    "-q",
    "-U",
    "trl",
    "peft",
    "bitsandbytes",
    "accelerate",
    "mlflow",
    "jsonschema",
    "rapidfuzz",
)
os.environ["PYTHONPATH"] = "src"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["MLFLOW_TRACKING_URI"] = f"file:{OUT}/mlruns"
os.environ["MLFLOW_EXPERIMENT_NAME"] = "kz-support-lora"

run("-m", "kz_support_lora.train_data", "build")
run("-m", "kz_support_lora.train_data", "filter")

train = [
    "-m",
    "kz_support_lora.train",
    "--model",
    MODEL,
    "--train",
    "data/train/train.jsonl",
    "--valid",
    "data/train/valid.jsonl",
]
infer = ["-m", "kz_support_lora.infer", "--model", MODEL, "--test", TEST]

# 1. Проверка: худший случай по памяти, сохранение адаптера, загрузка и генерация.
run(
    *train,
    "--out",
    "/tmp/smoke",
    "--smoke",
    "--limit",
    "16",
    "--max-steps",
    "3",
    "--batch",
    "4",
    "--valid-limit",
    "4",
    "--eval-steps",
    "3",
)
run(
    *infer,
    "--adapter",
    "/tmp/smoke/adapter",
    "--out",
    "/tmp/smoke_answers.jsonl",
    "--limit",
    "2",
)

# 2. Обучение и замер.
run(*train, "--out", OUT, "--mlflow")
out = f"{OUT}/answers.jsonl"
run(*infer, "--adapter", f"{OUT}/adapter", "--out", out)
run("-m", "kz_support_lora.evaluate", out, "--test", TEST)
subprocess.run(["rm", "-rf", f"{OUT}/checkpoints"], check=True)
