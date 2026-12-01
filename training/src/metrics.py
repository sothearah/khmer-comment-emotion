"""Classification metrics for the two tasks, overall and by language.

Macro averages are computed over classes that have support (at least one
true example) in the evaluated subset; classes with no support are listed
explicitly instead of silently counting as F1 = 0 or being hidden.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from data_loader import IGNORE_INDEX


def task_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict:
    """y_true may contain IGNORE_INDEX (unlabelled rows are excluded)."""
    keep = y_true != IGNORE_INDEX
    yt, yp = y_true[keep], y_pred[keep]
    n = int(keep.sum())
    if n == 0:
        return {"n": 0, "note": "no labelled examples"}
    ids = list(range(len(labels)))
    present = sorted(set(yt.tolist()))
    p, r, f, s = precision_recall_fscore_support(yt, yp, labels=ids, zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(yt, yp, labels=present, average="macro", zero_division=0)
    pred_counts = np.bincount(yp, minlength=len(labels))
    return {
        "n": n,
        "accuracy": float((yt == yp).mean()),
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1": float(mf),
        "macro_over_classes": [labels[i] for i in present],
        "classes_without_support": [labels[i] for i in ids if i not in present],
        "per_class": {
            labels[i]: {
                "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                "support": int(s[i]), "predicted": int(pred_counts[i]),
            }
            for i in ids
        },
        "confusion_matrix": {
            "labels": labels,
            "rows_true_cols_pred": confusion_matrix(yt, yp, labels=ids).tolist(),
        },
    }


def evaluate_frame(
    df: pd.DataFrame,
    s_true: np.ndarray, s_pred: np.ndarray,
    e_true: np.ndarray, e_pred: np.ndarray,
    sentiment_labels: list[str], emotion_labels: list[str],
) -> dict:
    """Overall + per-language + per-sentiment-label-source metrics."""
    def block(mask: np.ndarray) -> dict:
        return {
            "rows": int(mask.sum()),
            "sentiment": task_metrics(s_true[mask], s_pred[mask], sentiment_labels),
            "emotion": task_metrics(e_true[mask], e_pred[mask], emotion_labels),
        }

    out = {"overall": block(np.ones(len(df), dtype=bool)), "by_language": {}, "sentiment_by_label_source": {}}
    for lang in ("khmer", "english", "mixed"):
        mask = (df["language"] == lang).to_numpy()
        out["by_language"][lang] = block(mask) if mask.any() else {"rows": 0, "note": "no examples in this split"}
    src = df["sentiment_source"].fillna("<none>").to_numpy()
    for s in sorted(set(src) - {"<none>"}):
        mask = src == s
        out["sentiment_by_label_source"][s] = task_metrics(s_true[mask], s_pred[mask], sentiment_labels)
    return out


def headline(m: dict) -> dict:
    """Flat summary row for tables."""
    o = m["overall"]
    row = {
        "sentiment_accuracy": o["sentiment"].get("accuracy"),
        "sentiment_macro_f1": o["sentiment"].get("macro_f1"),
        "emotion_accuracy": o["emotion"].get("accuracy"),
        "emotion_macro_f1": o["emotion"].get("macro_f1"),
    }
    for lang, b in m["by_language"].items():
        if b.get("rows"):
            row[f"{lang}_sentiment_macro_f1"] = b["sentiment"].get("macro_f1")
            row[f"{lang}_emotion_macro_f1"] = b["emotion"].get("macro_f1")
        else:
            row[f"{lang}_sentiment_macro_f1"] = None
            row[f"{lang}_emotion_macro_f1"] = None
    return row
