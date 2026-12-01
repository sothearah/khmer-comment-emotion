"""Build the processed multi-task dataset and train/validation/test splits.

Run:  .venv\\Scripts\\python.exe -I training\\src\\build_dataset.py

Inputs : training/data/raw/ (see download_sources.py and manifest.json)
Outputs: training/data/processed/dataset.parquet   (all kept rows + split column)
         training/data/splits/{train,validation,test}.parquet
         training/data/reports/data_preparation_report.{json,md}

Design (docs/dataset.md):
  * Partial labels: each row may have a sentiment label, an emotion label, or
    both. Missing labels are None and are masked out of that task's loss.
  * Each label carries its provenance (human / weak rule / gold).
  * Splits are made by StratifiedGroupKFold so exact and near-duplicates
    always land in the same split, stratified on emotion|sentiment|language.
"""

from __future__ import annotations

import json
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from datasketch import MinHash, MinHashLSH
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_mapping import (  # noqa: E402
    EMOTION_LABELS,
    SENTIMENT_LABELS,
    SRC_HUMAN,
    SRC_WEAK_GOEMO,
    map_goemotions,
)
from preprocessing import dedupe_key, detect_language, has_content, normalize_text  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "training" / "data" / "raw"
PROCESSED = ROOT / "training" / "data" / "processed"
SPLITS = ROOT / "training" / "data" / "splits"
REPORTS = ROOT / "training" / "data" / "reports"

CONFIG = {
    "seed": 42,
    "split_fractions": {"train": 0.8, "validation": 0.1, "test": 0.1},
    "near_dup": {"shingle_chars": 5, "num_perm": 128, "jaccard_threshold": 0.8},
}
COLUMNS = [
    "uid", "source", "source_id", "source_split", "text", "language",
    "sentiment", "sentiment_source", "emotion", "emotion_source", "source_labels",
]


# ----------------------------------------------------------------- loaders
def load_goemotions(stats: dict) -> pd.DataFrame:
    d = RAW / "go_emotions" / "simplified"
    frames = []
    for split in ("train", "validation", "test"):
        df = pd.read_parquet(d / f"{split}-00000-of-00001.parquet")
        df["source_split"] = split
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    mapped = pd.DataFrame([map_goemotions(list(x)) for x in df["labels"]])
    out = pd.DataFrame({
        "uid": "go_emotions:" + df["id"].astype(str),
        "source": "go_emotions",
        "source_id": df["id"].astype(str),
        "source_split": df["source_split"],
        "text": df["text"],
        "sentiment": mapped["sentiment"],
        "sentiment_source": np.where(mapped["sentiment"].notna(), SRC_WEAK_GOEMO, None),
        "emotion": mapped["emotion"],
        "emotion_source": np.where(mapped["emotion"].notna(), SRC_HUMAN, None),
        "source_labels": mapped["source_labels"].apply(",".join),
    })
    stats["go_emotions"] = {
        "rows_loaded": len(df),
        "emotion_reason": dict(Counter(
            r if not r.startswith("unsupported:") else "unsupported" for r in mapped["emotion_reason"])),
        "emotion_unsupported_labels": dict(Counter(
            r.split(":", 1)[1] for r in mapped["emotion_reason"] if r.startswith("unsupported:")).most_common()),
        "sentiment_reason": dict(Counter(mapped["sentiment_reason"])),
    }
    return out


def khmer_sources_status() -> dict:
    """Khmer datasets are gated; they are added only after manual inspection."""
    status = {}
    for name in ("khmer_text_emotional", "khmer_polarity"):
        files = list((RAW / name / "data").glob("*.parquet")) if (RAW / name).exists() else []
        status[name] = (
            "downloaded - NOT yet included: inspect and approve label mapping first"
            if files else "not available (gated, access pending)"
        )
    return status


# ------------------------------------------------------------ dedup / groups
class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def minhash(key: str, k: int, num_perm: int) -> MinHash:
    m = MinHash(num_perm=num_perm, seed=1)
    shingles = {key[i : i + k] for i in range(max(1, len(key) - k + 1))}
    for s in shingles:
        m.update(s.encode("utf-8"))
    return m


def near_duplicate_groups(keys: list[str], cfg: dict) -> tuple[np.ndarray, list[tuple[int, int]]]:
    lsh = MinHashLSH(threshold=cfg["jaccard_threshold"], num_perm=cfg["num_perm"])
    hashes = []
    for i, k in enumerate(keys):
        m = minhash(k, cfg["shingle_chars"], cfg["num_perm"])
        hashes.append(m)
        lsh.insert(str(i), m)
    uf = UnionFind(len(keys))
    pairs = []
    for i, m in enumerate(hashes):
        for j in lsh.query(m):
            j = int(j)
            if j > i:
                uf.union(i, j)
                pairs.append((i, j))
    return np.array([uf.find(i) for i in range(len(keys))]), pairs


# ---------------------------------------------------------------- splitting
def assign_splits(df: pd.DataFrame, seed: int) -> pd.Series:
    strata = df["emotion"].fillna("none") + "|" + df["sentiment"].fillna("none") + "|" + df["language"]
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    folds = [test for _, test in sgkf.split(df, strata, groups=df["group_id"])]
    split = pd.Series("train", index=df.index)
    split.iloc[folds[0]] = "test"
    split.iloc[folds[1]] = "validation"
    return split


def distribution(df: pd.DataFrame, col: str) -> dict:
    return {str(k): int(v) for k, v in df[col].fillna("<none>").value_counts().items()}


# --------------------------------------------------------------------- main
def main() -> None:
    stats: dict = {"config": CONFIG, "stages": {}}
    stats["environment"] = {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    manifest_path = RAW / "manifest.json"
    stats["sources_manifest"] = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    stats["khmer_sources"] = khmer_sources_status()

    df = load_goemotions(stats)
    stats["stages"]["loaded"] = len(df)

    # 1. normalise + drop empty / content-free (e.g. "[NAME]. [NAME].", ":((")
    df["text"] = df["text"].map(normalize_text)
    empty = df["text"] == ""
    stats["stages"]["dropped_empty"] = int(empty.sum())
    df = df[~empty]
    no_content = ~df["text"].map(has_content)
    stats["stages"]["dropped_no_content"] = int(no_content.sum())
    stats["dropped_no_content_examples"] = df.loc[no_content, "text"].head(20).tolist()
    df = df[~no_content]

    # 2. drop rows with no usable label for either task (reported, not silent)
    unlabeled = df["sentiment"].isna() & df["emotion"].isna()
    stats["stages"]["dropped_no_target_label"] = int(unlabeled.sum())
    stats["dropped_no_target_label_source_labels"] = dict(
        Counter(df.loc[unlabeled, "source_labels"]).most_common(15))
    df = df[~unlabeled].copy()

    # 3. language category
    df["language"] = df["text"].map(detect_language)

    # 4. exact duplicates (on dedupe key): keep one if labels agree, drop all if they conflict
    df["dedupe_key"] = df["text"].map(dedupe_key)
    sig = df["sentiment"].fillna("-") + "|" + df["emotion"].fillna("-")
    n_sig = sig.groupby(df["dedupe_key"]).transform("nunique")
    conflict = n_sig > 1
    stats["stages"]["dropped_duplicate_label_conflict"] = int(conflict.sum())
    stats["duplicate_conflict_examples"] = (
        df.loc[conflict, ["text", "sentiment", "emotion", "source_labels"]].head(10).to_dict("records"))
    df = df[~conflict]
    dup = df["dedupe_key"].duplicated(keep="first")
    stats["stages"]["dropped_exact_duplicate"] = int(dup.sum())
    df = df[~dup].reset_index(drop=True)

    # 5. near-duplicate groups (kept, but forced into the same split)
    print(f"near-duplicate search over {len(df)} rows ...")
    groups, pairs = near_duplicate_groups(df["dedupe_key"].tolist(), CONFIG["near_dup"])
    df["group_id"] = groups
    gsize = pd.Series(groups).value_counts()
    stats["near_duplicates"] = {
        "candidate_pairs": len(pairs),
        "groups_with_2plus_rows": int((gsize > 1).sum()),
        "rows_in_multi_row_groups": int(gsize[gsize > 1].sum()),
        "largest_group": int(gsize.max()),
        "example_pairs": [
            {"a": df.at[i, "text"], "b": df.at[j, "text"]} for i, j in pairs[:8]
        ],
    }

    # 6. splits
    print("splitting ...")
    df["split"] = assign_splits(df, CONFIG["seed"])
    stats["stages"]["final_rows"] = len(df)

    # 7. leakage checks (must all be zero)
    keys_by_split = {s: set(df.loc[df["split"] == s, "dedupe_key"]) for s in ("train", "validation", "test")}
    groups_by_split = {s: set(df.loc[df["split"] == s, "group_id"]) for s in ("train", "validation", "test")}
    names = list(keys_by_split)
    leak = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            leak[f"exact_{a}&{b}"] = len(keys_by_split[a] & keys_by_split[b])
            leak[f"near_dup_group_{a}&{b}"] = len(groups_by_split[a] & groups_by_split[b])
    stats["leakage_checks"] = leak
    assert all(v == 0 for v in leak.values()), f"LEAKAGE DETECTED: {leak}"

    # 8. distributions
    per_split = {}
    for s in ("train", "validation", "test"):
        sub = df[df["split"] == s]
        per_split[s] = {
            "rows": len(sub),
            "emotion": distribution(sub, "emotion"),
            "sentiment": distribution(sub, "sentiment"),
            "language": distribution(sub, "language"),
            "sentiment_source": distribution(sub, "sentiment_source"),
            "both_labels": int((sub["emotion"].notna() & sub["sentiment"].notna()).sum()),
            "emotion_only": int((sub["emotion"].notna() & sub["sentiment"].isna()).sum()),
            "sentiment_only": int((sub["emotion"].isna() & sub["sentiment"].notna()).sum()),
        }
    stats["splits"] = per_split
    stats["missing_target_classes"] = {
        "emotion": [l for l in EMOTION_LABELS if l not in set(df["emotion"].dropna())],
        "sentiment": [l for l in SENTIMENT_LABELS if l not in set(df["sentiment"].dropna())],
        "language": [l for l in ("khmer", "english", "mixed") if l not in set(df["language"])],
    }

    # 9. save
    for p in (PROCESSED, SPLITS, REPORTS):
        p.mkdir(parents=True, exist_ok=True)
    keep = COLUMNS + ["group_id", "split"]
    df[keep].to_parquet(PROCESSED / "dataset.parquet", index=False)
    for s in ("train", "validation", "test"):
        df.loc[df["split"] == s, keep].to_parquet(SPLITS / f"{s}.parquet", index=False)
    (REPORTS / "data_preparation_report.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (REPORTS / "data_preparation_report.md").write_text(render_markdown(stats), encoding="utf-8")

    print(json.dumps({k: stats[k] for k in ("stages", "leakage_checks", "missing_target_classes")}, indent=1))
    for s, v in per_split.items():
        print(s, v["rows"], "| emotion", v["emotion"], "| sentiment", v["sentiment"])
    print(f"wrote {PROCESSED.relative_to(ROOT)}, {SPLITS.relative_to(ROOT)}, {REPORTS.relative_to(ROOT)}")


def render_markdown(s: dict) -> str:
    L = ["# Data preparation report", "",
         f"Built {s['environment']['built_utc']} (generated by `training/src/build_dataset.py`; do not edit by hand).", "",
         "## Sources", ""]
    for name, rec in s["sources_manifest"].items():
        L.append(f"- **{name}** — `{rec['repo_id']}` @ `{rec['revision'][:10]}` — status: {rec['status']} — license (as stated): {rec['license_as_stated']}")
    L += ["", "Khmer sources:", ""] + [f"- {k}: {v}" for k, v in s["khmer_sources"].items()]
    L += ["", "## Pipeline stages", "", "| Stage | Rows |", "|---|---:|"]
    L += [f"| {k} | {v:,} |" for k, v in s["stages"].items()]
    ge = s.get("go_emotions", {})
    if ge:
        L += ["", "## GoEmotions label handling", "",
              f"- Emotion outcome: {ge['emotion_reason']}",
              f"- Unsupported single labels (not forced into the taxonomy): {ge['emotion_unsupported_labels']}",
              f"- Weak sentiment outcome: {ge['sentiment_reason']}"]
    nd = s["near_duplicates"]
    L += ["", "## Near-duplicates", "",
          f"- Candidate pairs (MinHash Jaccard ≥ {s['config']['near_dup']['jaccard_threshold']}): {nd['candidate_pairs']}",
          f"- Multi-row groups: {nd['groups_with_2plus_rows']} ({nd['rows_in_multi_row_groups']} rows), largest {nd['largest_group']}",
          "- Groups are kept whole within one split.", "", "## Leakage checks (all must be 0)", ""]
    L += [f"- {k}: {v}" for k, v in s["leakage_checks"].items()]
    L += ["", "## Split distributions", ""]
    for split, v in s["splits"].items():
        L += [f"### {split} ({v['rows']:,} rows)", "",
              f"- Emotion: {v['emotion']}", f"- Sentiment: {v['sentiment']}",
              f"- Sentiment label source: {v['sentiment_source']}", f"- Language: {v['language']}",
              f"- Both labels: {v['both_labels']:,}; emotion only: {v['emotion_only']:,}; sentiment only: {v['sentiment_only']:,}", ""]
    L += ["## Missing target classes", "", f"{s['missing_target_classes']}", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
