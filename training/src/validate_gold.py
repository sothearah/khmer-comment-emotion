"""Validate a hand-labelled gold CSV (read-only; never modifies the file).

Run:  .venv\\Scripts\\python.exe -I training\\src\\validate_gold.py PATH.csv [--second PATH2.csv]

Checks required columns, allowed label values, UTF-8 decoding, empty and
duplicate texts, likely un-anonymised personal data, and reports the
detected language mix and class counts. With --second, reports agreement
(percent and Cohen's kappa) between two labelling passes on shared ids.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_mapping import EMOTION_LABELS, SENTIMENT_LABELS  # noqa: E402
from preprocessing import dedupe_key, detect_language, normalize_text  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

REQUIRED = ["id", "text", "sentiment", "emotion", "confidence", "source_type", "annotator"]
ALLOWED = {
    "sentiment": set(SENTIMENT_LABELS),
    "emotion": set(EMOTION_LABELS),
    "confidence": {"sure", "unsure"},
    "source_type": {"facebook", "youtube", "tiktok", "news", "forum", "other"},
}
PII = {
    "url": re.compile(r"https?://|www\.", re.I),
    "mention": re.compile(r"(?<!\w)@\w+"),
    "phone_like": re.compile(r"(?:\+?855|0)\s?\d{2}[\s-]?\d{3}[\s-]?\d{3,4}"),
}


def load(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    except UnicodeDecodeError:
        sys.exit("ERROR: file is not UTF-8. In Excel use 'Save As -> CSV UTF-8 (Comma delimited)'.")
    return df.apply(lambda c: c.str.strip())


def validate(df: pd.DataFrame) -> int:
    errors = 0
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        print(f"ERROR missing columns: {missing}")
        return 1
    for col, allowed in ALLOWED.items():
        bad = df[~df[col].str.lower().isin(allowed)]
        for _, r in bad.iterrows():
            print(f"ERROR row id={r['id']!r}: {col}={r[col]!r} not in {sorted(allowed)}")
        errors += len(bad)
    for _, r in df[df["text"].map(normalize_text) == ""].iterrows():
        print(f"ERROR row id={r['id']!r}: empty text")
        errors += 1
    for i in df[df["id"].duplicated(keep=False)]["id"].unique():
        print(f"ERROR duplicate id {i!r}")
        errors += 1
    keys = df["text"].map(dedupe_key)
    for k in keys[keys.duplicated(keep=False) & (keys != "")].unique():
        print(f"WARNING duplicate text (ids {df.loc[keys == k, 'id'].tolist()})")
    for name, rx in PII.items():
        for _, r in df[df["text"].str.contains(rx)].iterrows():
            print(f"WARNING row id={r['id']!r}: possible {name} - replace with a placeholder")
    return errors


def summary(df: pd.DataFrame) -> None:
    df = df.assign(language=df["text"].map(lambda t: detect_language(normalize_text(t))))
    print(f"\nrows: {len(df)}")
    for col in ("language", "sentiment", "emotion", "confidence", "source_type"):
        print(f"{col:12s} {df[col].str.lower().value_counts().to_dict()}")
    print("\nemotion x sentiment:")
    print(pd.crosstab(df["emotion"].str.lower(), df["sentiment"].str.lower()).to_string())


def agreement(a: pd.DataFrame, b: pd.DataFrame) -> None:
    m = a.merge(b, on="id", suffixes=("_1", "_2"))
    print(f"\nagreement on {len(m)} shared ids:")
    for task in ("sentiment", "emotion"):
        x, y = m[f"{task}_1"].str.lower(), m[f"{task}_2"].str.lower()
        print(f"  {task:9s} agree={100 * (x == y).mean():.1f}%  cohen_kappa={cohen_kappa_score(x, y):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("--second", type=Path, help="a second labelling pass of (some of) the same ids")
    args = ap.parse_args()
    df = load(args.path)
    errors = validate(df)
    summary(df)
    if args.second:
        agreement(df, load(args.second))
    print(f"\n{'FAILED' if errors else 'OK'}: {errors} error(s)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
