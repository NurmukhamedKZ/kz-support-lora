"""Готовит папку ядра Kaggle для одного эксперимента.

    python kaggle_runs/make.py noswap --train train_noswap
    python kaggle_runs/make.py qwen1p7b --model Qwen/Qwen3-1.7B
    python kaggle_runs/make.py n500 --limit 500
    python kaggle_runs/make.py kazllm --baseline --model issai/LLama-3.1-KazLLM-1.0-8B
    python kaggle_runs/make.py vllm --bench
"""

import argparse
import json
from pathlib import Path

USER = "nurmukhamedashekey"

parser = argparse.ArgumentParser()
parser.add_argument("name")
parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
parser.add_argument("--train", default="train", help="файл в data/train без .jsonl")
parser.add_argument("--limit", type=int)
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--baseline", action="store_true", help="замер без обучения")
parser.add_argument("--bench", action="store_true", help="vLLM: задержка и constrained")
args = parser.parse_args()

here = Path(__file__).parent
out = here / args.name
out.mkdir(exist_ok=True)
config = {
    "name": args.name,
    "model": args.model,
    "train": args.train,
    "limit": args.limit,
    "epochs": args.epochs,
}
template = "baseline_template.py" if args.baseline else "template.py"
if args.bench:
    template = "bench_template.py"
code = (here / template).read_text(encoding="utf-8")
(out / "train_main.py").write_text(
    code.replace("__CONFIG__", repr(config)), encoding="utf-8"
)
metadata = {
    "id": f"{USER}/kz-support-lora-{args.name}",
    "title": f"kz-support-lora-{args.name}",
    "code_file": "train_main.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": True,
    "enable_internet": True,
    "dataset_sources": [],
    "competition_sources": [],
    # адаптер для замера лежит в выводе ядра основного обучения
    "kernel_sources": [f"{USER}/kz-support-lora-train"] if args.bench else [],
    "model_sources": [],
}
(out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print(out)
