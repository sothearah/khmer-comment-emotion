"""Convert an exported fp32 package into the low-RAM "compact" format and verify it.

Run:
  .venv\\Scripts\\python.exe -I scripts\\make_compact.py models\\khmersense-lora models\\khmersense-compact

The compact package must reproduce the source package's logits bit-for-bit
on every validation text (plus Khmer/mixed examples); otherwise it is deleted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training" / "src"))
from runtime import load_package, save_compact_encoder  # noqa: E402

EXTRA = ["ខ្ញុំសប្បាយចិត្តណាស់", "Meeting នេះ boring ណាស់", "Wow ម្ហូបនេះឆ្ងាញ់ណាស់ 😋",
         "សេវាកម្មនៅហាងនេះយឺតពេក ខ្ញុំខឹងណាស់!", "ខ្ញុំ stress ពេក because of deadline"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    a = ap.parse_args()
    src, dst = ROOT / a.src, ROOT / a.dst
    pkg = load_package(src)
    if pkg.format != "standard":
        sys.exit(f"source must be a standard fp32 package, got {pkg.format}")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("encoder"))
    save_compact_encoder(pkg.model.encoder, dst / "encoder")

    import pandas as pd
    texts = pd.read_parquet(ROOT / "training/data/splits/validation.parquet")["text"].tolist() + EXTRA
    comp = load_package(dst)
    assert comp.format == "compact"
    worst = 0.0
    for i in range(0, len(texts), 64):
        a_s, a_e, _ = pkg.logits(texts[i : i + 64])
        b_s, b_e, _ = comp.logits(texts[i : i + 64])
        worst = max(worst, float((a_s - b_s).abs().max()), float((a_e - b_e).abs().max()))
    print(f"compact vs standard on {len(texts)} texts: max |logit diff| = {worst:.2e}")
    if worst != 0.0:
        shutil.rmtree(dst)
        sys.exit("compact package is not bit-identical; removed")

    man = json.loads((dst / "export_manifest.json").read_text(encoding="utf-8"))
    files = {str(p.relative_to(dst)).replace("\\", "/"): {"bytes": p.stat().st_size}
             for p in sorted(dst.rglob("*")) if p.is_file() and p.name != "export_manifest.json"}
    for f, info in files.items():
        if f.endswith((".safetensors", ".npy")):
            info["sha256"] = sha256(dst / f)
    man.update({"format": "compact", "compact_source": a.src.replace("\\", "/"), "files": files,
                "total_bytes": sum(v["bytes"] for v in files.values())})
    man["verification"]["compact_vs_standard_max_abs_logit_diff"] = worst
    man["verification"]["compact_vs_standard_texts"] = len(texts)
    (dst / "export_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {dst.relative_to(ROOT)} ({man['total_bytes'] / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
