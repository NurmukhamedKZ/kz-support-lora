"""Замер базовой модели (без обучения) на Kaggle (T4), полный промпт со схемами.

    python kaggle_runs/make.py kazllm --baseline --model issai/LLama-3.1-KazLLM-1.0-8B
    kaggle kernels push -p kaggle_runs/kazllm --accelerator NvidiaTeslaT4

Закрытые модели: секрет `HF_TOKEN` добавляется к ядру вручную (Add-ons → Secrets).
"""

import os
import subprocess
import sys

CONFIG = __CONFIG__  # noqa: F821 (подставляет make.py)
NAME, MODEL = CONFIG["name"], CONFIG["model"]
OUT = f"/kaggle/working/{NAME}"
TEST = "data/synth/test.jsonl"


def run(*args: str) -> None:
    subprocess.run([sys.executable, *args], check=True)


from kaggle_secrets import UserSecretsClient

os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")

subprocess.run(
    ["git", "clone", "--depth", "1", "https://github.com/NurmukhamedKZ/kz-support-lora", "/tmp/repo"],
    check=True,
)
os.chdir("/tmp/repo")
subprocess.run(["git", "log", "--oneline", "-1"], check=True)
run("-m", "pip", "install", "-q", "-U", "bitsandbytes", "jsonschema")
os.environ["PYTHONPATH"] = "src"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.makedirs(OUT, exist_ok=True)

infer = ["-m", "kz_support_lora.infer", "--model", MODEL, "--test", TEST]
# Проверка на 3 примерах: сырые ответы видны в логе до долгого прогона.
run(*infer, "--out", "/tmp/smoke.jsonl", "--limit", "3")
with open("/tmp/smoke.jsonl", encoding="utf-8") as smoke:
    print(smoke.read()[:3000], flush=True)

out = f"{OUT}/answers.jsonl"
run(*infer, "--out", out)
run("-m", "kz_support_lora.evaluate", out, "--test", TEST)
