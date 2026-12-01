"""Measure the RAM an inference process needs for an exported package.

Run in a FRESH process (one package per run):
  .venv\\Scripts\\python.exe -I scripts\\measure_inference_ram.py models\\khmersense-lora [--out file.json]

Reports, at each stage: working set (RSS), peak working set, and private
(committed) bytes. "App RAM" = peak working set of the whole process,
including Python, torch and transformers themselves.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import psutil

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training" / "src"))
PROC = psutil.Process(os.getpid())


def snap() -> dict:
    mi = PROC.memory_info()
    return {"rss_mb": round(mi.rss / 2**20, 1), "peak_mb": round(getattr(mi, "peak_wset", mi.rss) / 2**20, 1),
            "private_mb": round(getattr(mi, "private", getattr(mi, "vms", 0)) / 2**20, 1)}


TEXTS = [
    "ខ្ញុំសប្បាយចិត្តណាស់", "I am very disappointed", "ថ្ងៃនេះ so amazing", "Meeting នេះ boring ណាស់",
    "សេវាកម្មនៅហាងនេះយឺតពេក ខ្ញុំខឹងណាស់!", "What a surprise, I didn't expect that at all!",
    "ខ្ញុំ stress ពេក because of deadline", "Wow ម្ហូបនេះឆ្ងាញ់ណាស់ 😋",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("package")
    ap.add_argument("--out")
    ap.add_argument("--with-gradio", action="store_true", help="also import gradio (the demo app's full footprint)")
    args = ap.parse_args()
    r = {"package": args.package, "with_gradio": args.with_gradio, "stages": {}}
    r["stages"]["python_start"] = snap()
    import torch  # noqa: F401
    r["stages"]["after_import_torch"] = snap()
    import transformers  # noqa: F401
    from runtime import load_package
    if args.with_gradio:
        import gradio  # noqa: F401
    r["stages"]["after_imports"] = snap()
    t = time.perf_counter()
    pkg = load_package(ROOT / args.package)
    r["load_seconds"] = round(time.perf_counter() - t, 2)
    r["format"] = pkg.format
    r["stages"]["after_load"] = snap()
    params = sum(p.numel() for p in pkg.model.parameters())
    r["parameters"] = params
    r["param_mb_fp32"] = round(params * 4 / 2**20, 1)

    single = []
    for i in range(30):
        t = time.perf_counter()
        pkg.logits([TEXTS[i % len(TEXTS)]])
        single.append((time.perf_counter() - t) * 1000)
    r["single_text_latency_ms_median"] = round(statistics.median(single[5:]), 1)
    batch = (TEXTS * 13)[:100]
    t = time.perf_counter()
    for i in range(0, 100, 32):
        pkg.logits(batch[i : i + 32])
    r["batch100_seconds"] = round(time.perf_counter() - t, 2)
    r["stages"]["after_inference"] = snap()
    r["app_peak_mb"] = r["stages"]["after_inference"]["peak_mb"]
    print(json.dumps(r, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(r, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
