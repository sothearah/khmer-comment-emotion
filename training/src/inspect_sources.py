"""Profile downloaded source datasets (inspection only, no transformation).

Run:  .venv\\Scripts\\python.exe -I training\\src\\inspect_sources.py
Writes: training/data/reports/source_inspection.json

Reports schema, row counts, empty/duplicate texts, cross-split duplicates,
text-length stats, label distributions, script mix (Khmer/Latin), and for
GoEmotions the multi-label structure and rater agreement.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "training" / "data" / "raw"
OUT = ROOT / "training" / "data" / "reports" / "source_inspection.json"

KHMER = re.compile(r"[ក-៿᧠-᧿]")
LATIN = re.compile(r"[A-Za-z]")

GOEMO_NAMES = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion",
    "curiosity", "desire", "disappointment", "disapproval", "disgust", "embarrassment",
    "excitement", "fear", "gratitude", "grief", "joy", "love", "nervousness", "optimism",
    "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral",
]
DAIR_NAMES = ["sadness", "joy", "love", "anger", "fear", "surprise"]
# Direct (same-name) correspondences only; anything else is "unsupported".
TARGET = ["joy", "sadness", "anger", "fear", "surprise", "stress", "neutral"]


def script_mix(texts: pd.Series) -> dict:
    k = texts.str.contains(KHMER)
    l = texts.str.contains(LATIN)
    return {
        "khmer_only": int((k & ~l).sum()),
        "latin_only": int((~k & l).sum()),
        "both": int((k & l).sum()),
        "neither": int((~k & ~l).sum()),
    }


def basic(df: pd.DataFrame, text_col: str = "text") -> dict:
    t = df[text_col].astype("string")
    stripped = t.fillna("").str.strip()
    norm = stripped.str.lower().str.replace(r"\s+", " ", regex=True)
    lens = stripped.str.len()
    return {
        "rows": len(df),
        "columns": {c: str(df[c].dtype) for c in df.columns},
        "null_text": int(t.isna().sum()),
        "empty_text": int((stripped == "").sum()),
        "exact_duplicate_rows_text": int(stripped.duplicated().sum()),
        "normalized_duplicate_text": int(norm.duplicated().sum()),
        "chars": {
            "min": int(lens.min()),
            "p50": float(lens.median()),
            "p95": float(lens.quantile(0.95)),
            "max": int(lens.max()),
        },
        "script_mix": script_mix(stripped),
    }


def cross_split_dupes(splits: dict[str, pd.DataFrame]) -> dict:
    norm = {k: set(v["text"].str.strip().str.lower().str.replace(r"\s+", " ", regex=True)) for k, v in splits.items()}
    names = list(norm)
    return {
        f"{a}&{b}": len(norm[a] & norm[b]) for i, a in enumerate(names) for b in names[i + 1 :]
    }


def samples(df: pd.DataFrame, label_col: str, labels, n: int = 3, seed: int = 0) -> dict:
    out = {}
    for lab in labels:
        sub = df[df[label_col] == lab]
        out[str(lab)] = sub["text"].sample(min(n, len(sub)), random_state=seed).tolist() if len(sub) else []
    return out


report: dict = {}

# ---------------------------------------------------------------- GoEmotions
ge_dir = RAW / "go_emotions"
if (ge_dir / "simplified").exists():
    print("=== GoEmotions (simplified) ===")
    splits = {s: pd.read_parquet(ge_dir / f"simplified/{s}-00000-of-00001.parquet") for s in ("train", "validation", "test")}
    ge: dict = {"splits": {}}
    for s, df in splits.items():
        info = basic(df)
        n_labels = df["labels"].apply(len)
        info["labels_per_example"] = {int(k): int(v) for k, v in n_labels.value_counts().sort_index().items()}
        single = df[n_labels == 1].copy()
        single["label"] = single["labels"].apply(lambda x: GOEMO_NAMES[x[0]])
        info["single_label_distribution"] = single["label"].value_counts().to_dict()
        in_target = single["label"].isin(TARGET)
        info["single_label_in_target_taxonomy"] = int(in_target.sum())
        info["single_label_in_target_by_class"] = single.loc[in_target, "label"].value_counts().to_dict()
        info["placeholder_tokens"] = {
            tok: int(df["text"].str.contains(re.escape(tok)).sum()) for tok in ("[NAME]", "[RELIGION]")
        }
        ge["splits"][s] = info
        print(f"{s:10s} rows={info['rows']:6d} single-label={int((n_labels==1).sum())} in-target={info['single_label_in_target_taxonomy']}")
    ge["cross_split_normalized_text_overlap"] = cross_split_dupes(splits)
    tr = splits["train"][splits["train"]["labels"].apply(len) == 1].copy()
    tr["label"] = tr["labels"].apply(lambda x: GOEMO_NAMES[x[0]])
    ge["samples_train_single_label"] = samples(tr, "label", [l for l in TARGET if l != "stress"] + ["nervousness", "love"])
    report["go_emotions_simplified"] = ge

    # Raw: one row per (comment, rater). Measures agreement.
    print("=== GoEmotions (raw, per-rater) ===")
    raw = pd.read_parquet(ge_dir / "raw/train-00000-of-00001.parquet")
    per_comment = raw.groupby("id")
    n_raters = per_comment.size()
    unclear = raw.groupby("id")["example_very_unclear"].any()
    # For each target-name emotion: of comments where >=1 rater chose it, share where >=2 raters agreed.
    agree = {}
    for lab in [l for l in TARGET if l != "stress"] + ["nervousness"]:
        votes = per_comment[lab].sum()
        any_ = int((votes >= 1).sum())
        agree[lab] = {"comments_with_any_vote": any_, "share_with_2plus_votes": round(float((votes >= 2).sum()) / any_, 3) if any_ else None}
    report["go_emotions_raw"] = {
        "rows_rater_annotations": len(raw),
        "unique_comments": int(raw["id"].nunique()),
        "unique_raters": int(raw["rater_id"].nunique()),
        "raters_per_comment": {int(k): int(v) for k, v in n_raters.value_counts().sort_index().items()},
        "comments_flagged_very_unclear_by_any_rater": int(unclear.sum()),
        "subreddits": int(raw["subreddit"].nunique()),
        "agreement_by_label": agree,
    }
    print(json.dumps(report["go_emotions_raw"], indent=1)[:1500])

# ------------------------------------------------------------ dair-ai emotion
da_dir = RAW / "dair_ai_emotion"
if (da_dir / "split").exists():
    print("=== dair-ai/emotion ===")
    splits = {s: pd.read_parquet(da_dir / f"split/{s}-00000-of-00001.parquet") for s in ("train", "validation", "test")}
    da: dict = {"splits": {}}
    for s, df in splits.items():
        df = df.assign(label_name=df["label"].map(dict(enumerate(DAIR_NAMES))))
        splits[s] = df
        info = basic(df)
        info["label_distribution"] = df["label_name"].value_counts().to_dict()
        info["has_uppercase"] = int(df["text"].str.contains(r"[A-Z]").sum())
        info["has_punctuation"] = int(df["text"].str.contains(r"[.,!?;:'\"]").sum())
        # Same text with different labels = label conflict.
        g = df.groupby(df["text"].str.strip())["label_name"].nunique()
        info["texts_with_conflicting_labels"] = int((g > 1).sum())
        da["splits"][s] = info
        print(f"{s:10s} rows={info['rows']:6d} dupes={info['exact_duplicate_rows_text']} conflicts={info['texts_with_conflicting_labels']} labels={info['label_distribution']}")
    da["cross_split_normalized_text_overlap"] = cross_split_dupes(splits)
    da["samples_train"] = samples(splits["train"], "label_name", DAIR_NAMES)
    report["dair_ai_emotion"] = da

# --------------------------------------------------- Khmer (once accessible)
for name in ("khmer_text_emotional", "khmer_polarity"):
    d = RAW / name / "data"
    files = sorted(d.glob("*.parquet")) if d.exists() else []
    if not files:
        report[name] = {"status": "not downloaded (gated)"}
        continue
    print(f"=== {name} ===")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    info = basic(df)
    for col in df.columns:
        if col != "text" and df[col].dtype == object and df[col].nunique() < 50:
            info[f"distribution_{col}"] = df[col].value_counts().to_dict()
            info[f"samples_by_{col}"] = samples(df, col, df[col].unique().tolist())
    if "label" not in df.columns:
        info["samples_random"] = df["text"].sample(10, random_state=0).tolist()
    report[name] = info
    print(json.dumps(info, ensure_ascii=False, indent=1)[:3000])

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\nreport: {OUT.relative_to(ROOT)}")
