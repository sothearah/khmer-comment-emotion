"""Assemble the Hugging Face Space folder from the project sources.

Run:  .venv\\Scripts\\python.exe -I scripts\\build_space.py --checkpoint training/outputs/lora_runs/lora_5k/best

Copies the runtime modules and the small LoRA checkpoint (adapter + heads +
config, ~6 MB) into space/. The base model is downloaded by the Space itself.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT / "space"
MODULES = ["model.py", "label_mapping.py", "vocab_trim.py", "quantize.py", "preprocessing.py", "runtime.py"]
CKPT_FILES = ["heads.safetensors", "khmersense_config.json", "adapter/adapter_config.json",
              "adapter/adapter_model.safetensors"]


def main() -> None:
    global SPACE
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="space", help="target folder (space/ for a Space, hf_model/ for a model repo)")
    ap.add_argument("--package", help="pre-built compact package to include as package/ (e.g. models/khmersense-compact)")
    args = ap.parse_args()
    SPACE = ROOT / args.out
    if args.out != "space":  # model repo: reuse the tested Space app + requirements
        SPACE.mkdir(parents=True, exist_ok=True)
        for f in ("app.py", "requirements.txt"):
            shutil.copy2(ROOT / "space" / f, SPACE / f)
    src = ROOT / "training" / "src"
    dst_src = SPACE / "khmersense_src"
    if dst_src.exists():
        shutil.rmtree(dst_src)
    dst_src.mkdir(parents=True)
    for m in MODULES:
        shutil.copy2(src / m, dst_src / m)
    ck = ROOT / args.checkpoint
    dst_ck = SPACE / "checkpoint"
    if dst_ck.exists():
        shutil.rmtree(dst_ck)
    for f in CKPT_FILES:
        (dst_ck / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ck / f, dst_ck / f)
    if args.package:
        dst_pkg = SPACE / "package"
        if dst_pkg.exists():
            shutil.rmtree(dst_pkg)
        shutil.copytree(ROOT / args.package, dst_pkg)
    total = sum(p.stat().st_size for p in SPACE.rglob("*") if p.is_file())
    print(f"space/ assembled from {args.checkpoint}: {total / 2**20:.1f} MB")
    for p in sorted(SPACE.rglob("*")):
        if p.is_file():
            print("  ", p.relative_to(SPACE))


if __name__ == "__main__":
    main()
