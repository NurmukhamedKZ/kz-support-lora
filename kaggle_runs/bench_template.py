"""vLLM-замер обученной модели на Kaggle (T4): адаптер берётся из вывода ядра обучения.

    python kaggle_runs/make.py vllm --bench
    kaggle kernels push -p kaggle_runs/vllm --accelerator NvidiaTeslaT4
"""

import glob
import os
import subprocess
import sys

CONFIG = __CONFIG__  # noqa: F821 (подставляет make.py)
MODEL = CONFIG["model"]
OUT = f"/kaggle/working/{CONFIG['name']}"
TEST = "data/synth/test.jsonl"


def run(*args: str, check: bool = True) -> int:
    return subprocess.run([sys.executable, *args], check=check).returncode


adapters = glob.glob("/kaggle/input/**/qwen4b_lora/adapter", recursive=True)
assert len(adapters) == 1, adapters
print("адаптер:", adapters[0], flush=True)

subprocess.run(
    ["git", "clone", "--depth", "1", "https://github.com/NurmukhamedKZ/kz-support-lora", "/tmp/repo"],
    check=True,
)
os.chdir("/tmp/repo")
subprocess.run(["git", "log", "--oneline", "-1"], check=True)
run("-m", "pip", "install", "-q", "vllm", "peft", "jsonschema")
# В образе Kaggle старый torchao: peft с ним не загружается, а нам он не нужен.
run("-m", "pip", "uninstall", "-q", "-y", "torchao")
os.environ["PYTHONPATH"] = "src"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

bench = ["-m", "kz_support_lora.serve_bench"]
run(*bench, "merge", "--model", MODEL, "--adapter", adapters[0], "--out", "/tmp/merged")
common = [*bench, "bench", "--model", "/tmp/merged", "--test", TEST]
# Проверка на 8 примерах, чтобы не узнать о поломке после долгого прогона.
run(*common, "--out", "/tmp/smoke", "--limit", "8")
with open("/tmp/smoke/answers_plain.jsonl", encoding="utf-8") as smoke:
    print(smoke.read()[:2000], flush=True)

run(*common, "--out", OUT)
run("-m", "kz_support_lora.evaluate", f"{OUT}/answers_plain.jsonl", "--test", TEST)
# Отдельно: если constrained decoding не заработает, обычный замер уже сохранён.
if run(*common, "--out", OUT, "--constrained", check=False):
    sys.exit("constrained decoding не прошёл (см. лог выше); обычный замер сохранён")
run("-m", "kz_support_lora.evaluate", f"{OUT}/answers_constrained.jsonl", "--test", TEST)
