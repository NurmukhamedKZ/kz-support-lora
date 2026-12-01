"""Базовые замеры на Kaggle (T4).

    kaggle kernels push -p kaggle --accelerator NvidiaTeslaT4
    kaggle kernels output <user>/kz-support-lora-baselines -p results/kaggle

Код и тест берутся из GitHub. KazLLM здесь нет: нужен токен Hugging Face.
"""

import os
import subprocess
import sys

LIMIT = 0  # 0 — весь тест
RUNS = {
    "qwen4b": ["--model", "Qwen/Qwen3-4B-Instruct-2507"],
    "qwen4b_fewshot": ["--model", "Qwen/Qwen3-4B-Instruct-2507", "--fewshot"],
    "qwen1.7b": ["--model", "Qwen/Qwen3-1.7B"],
}
TEST = "data/synth/test.jsonl"
OUT = "/kaggle/working"


def run(*args: str, check: bool = True) -> int:
    return subprocess.run([sys.executable, *args], check=check).returncode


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
run("-m", "pip", "install", "-q", "-U", "bitsandbytes", "jsonschema")
os.environ["PYTHONPATH"] = "src"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # на одной T4, как в замерах задержки

failed = []
for name, flags in RUNS.items():
    out = f"{OUT}/{name}.jsonl"
    command = ["-m", "kz_support_lora.infer", *flags, "--test", TEST, "--out", out]
    if LIMIT:
        command += ["--limit", str(LIMIT)]
    if run(*command, check=False):
        failed.append(name)
        continue
    partial = ["--partial"] if LIMIT else []
    run("-m", "kz_support_lora.evaluate", out, "--test", TEST, *partial)

if failed:
    sys.exit(f"не прошли: {failed}")
