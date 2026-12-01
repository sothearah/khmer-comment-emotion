"""Compare exported packages on the VALIDATION split (test split stays untouched).

Run:
  .venv\\Scripts\\python.exe -I scripts\\compare_packages.py models\\khmersense-lora models\\khmersense-lora-int8 \\
      --out evaluation\\benchmarks\\package_comparison.json

For each package: accuracy / macro F1 per task, overall and by language.
Between the first package (reference) and the others: prediction agreement and
max probability difference. For quantized packages also: whether a text's
prediction depends on which other texts share its batch (dynamic int8
quantizes activations per batch tensor).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training" / "src"))

from data_loader import label_ids, load_split  # noqa: E402
from export_model import load_package  # noqa: E402
from label_mapping import EMOTION2ID, EMOTION_LABELS, SENTIMENT2ID, SENTIMENT_LABELS  # noqa: E402
from metrics import evaluate_frame, headline  # noqa: E402


def predict(pkg, texts: list[str], bs: int) -> tuple[np.ndarray, np.ndarray]:
    s, e = [], []
    for i in range(0, len(texts), bs):
        sl, el, _ = pkg.logits(texts[i : i + bs])
        s.append(sl.softmax(-1).numpy()); e.append(el.softmax(-1).numpy())
    return np.concatenate(s), np.concatenate(e)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("packages", nargs="+")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--batch-dependence-rows", type=int, default=300)
    ap.add_argument("--out")
    ap.add_argument("--split", choices=["validation", "test"], default="validation",
                    help="use 'test' only for the final evaluation of a chosen model")
    args = ap.parse_args()

    df = load_split(ROOT / f"training/data/splits/{args.split}.parquet")
    texts = df["text"].tolist()
    s_true, e_true = label_ids(df["sentiment"], SENTIMENT2ID), label_ids(df["emotion"], EMOTION2ID)
    result, preds = {"split": args.split, "rows": len(df), "packages": {}}, {}
    for p in args.packages:
        pkg = load_package(ROOT / p)
        t = time.perf_counter()
        sp, ep = predict(pkg, texts, args.batch_size)
        secs = time.perf_counter() - t
        m = evaluate_frame(df, s_true, sp.argmax(1), e_true, ep.argmax(1), SENTIMENT_LABELS, EMOTION_LABELS)
        entry = {"quantization": pkg.manifest.get("quantization", "none"), "trim": pkg.manifest.get("trim"),
                 "seconds": round(secs, 1), "texts_per_second": round(len(texts) / secs, 1),
                 "headline": headline(m), "metrics": m}
        if entry["quantization"] != "none":
            n = args.batch_dependence_rows
            s1, e1 = predict(pkg, texts[:n], 1)
            entry["batch_dependence"] = {
                "rows": n,
                "sentiment_pred_agreement_single_vs_batched": float((s1.argmax(1) == sp[:n].argmax(1)).mean()),
                "emotion_pred_agreement_single_vs_batched": float((e1.argmax(1) == ep[:n].argmax(1)).mean()),
                "max_abs_prob_diff": float(max(np.abs(s1 - sp[:n]).max(), np.abs(e1 - ep[:n]).max())),
            }
        result["packages"][p] = entry
        preds[p] = (sp, ep)
        h = entry["headline"]
        print(f"{p}: sent acc={h['sentiment_accuracy']:.4f} F1={h['sentiment_macro_f1']:.4f} | "
              f"emo acc={h['emotion_accuracy']:.4f} F1={h['emotion_macro_f1']:.4f} | {entry['texts_per_second']} texts/s"
              + (f" | batch dependence {entry['batch_dependence']}" if "batch_dependence" in entry else ""))
        del pkg
    ref = args.packages[0]
    result["agreement_vs_reference"] = {}
    for p in args.packages[1:]:
        (rs, re_), (ps, pe) = preds[ref], preds[p]
        result["agreement_vs_reference"][p] = {
            "reference": ref,
            "sentiment_pred_agreement": float((rs.argmax(1) == ps.argmax(1)).mean()),
            "emotion_pred_agreement": float((re_.argmax(1) == pe.argmax(1)).mean()),
            "sentiment_max_abs_prob_diff": float(np.abs(rs - ps).max()),
            "emotion_max_abs_prob_diff": float(np.abs(re_ - pe).max()),
            "sentiment_mean_abs_prob_diff": float(np.abs(rs - ps).mean()),
            "emotion_mean_abs_prob_diff": float(np.abs(re_ - pe).mean()),
        }
        print(f"agreement {p} vs {ref}: {result['agreement_vs_reference'][p]}")
    if args.out:
        Path(ROOT / args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
