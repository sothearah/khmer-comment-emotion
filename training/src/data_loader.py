"""Load processed splits and turn them into model-ready batches.

Missing labels (a row without a sentiment or emotion label) become
IGNORE_INDEX (-100) so the corresponding task loss skips that row.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from label_mapping import EMOTION2ID, IGNORE_INDEX, SENTIMENT2ID  # noqa: F401 (re-exported)


def load_split(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    required = {"uid", "text", "language", "sentiment", "emotion"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return df.reset_index(drop=True)


def label_ids(values: pd.Series, mapping: dict[str, int]) -> np.ndarray:
    """Map label strings to ids; None/NaN -> IGNORE_INDEX; unknown label -> error."""
    out = np.full(len(values), IGNORE_INDEX, dtype=np.int64)
    for i, v in enumerate(values):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        if v not in mapping:
            raise ValueError(f"unknown label {v!r}; expected one of {list(mapping)}")
        out[i] = mapping[v]
    return out


class MultiTaskDataset(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame):
        self.texts = df["text"].tolist()
        self.sentiment = label_ids(df["sentiment"], SENTIMENT2ID)
        self.emotion = label_ids(df["emotion"], EMOTION2ID)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, i: int) -> dict:
        return {"text": self.texts[i], "sentiment": self.sentiment[i], "emotion": self.emotion[i]}


class Collator:
    """Tokenise a list of examples, padding only to the longest in the batch."""

    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: list[dict]) -> dict:
        enc = self.tokenizer(
            [b["text"] for b in batch],
            padding="longest",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        enc["sentiment_labels"] = torch.tensor([b["sentiment"] for b in batch], dtype=torch.long)
        enc["emotion_labels"] = torch.tensor([b["emotion"] for b in batch], dtype=torch.long)
        return dict(enc)


def sample_train(df: pd.DataFrame, n: int | None, mode: str, seed: int) -> pd.DataFrame:
    """Pick a training subset of n rows (None or n >= len(df): all rows).

    * stratified       - proportional to the emotion|sentiment distribution
    * balanced_emotion - half of n split equally over the emotion classes present
                         (capped at availability), the rest from rows without an
                         emotion label, proportional to sentiment. (Used for run
                         lora_2k; it starves neutral sentiment, ~8% vs ~34% natural.)
    * balanced_emotion_natural_sentiment - same emotion half, then each sentiment
                         class (incl. "no sentiment label") is topped up from the
                         remaining rows to its natural share of the full split.
    """
    if n is None or n >= len(df):
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if mode == "balanced_emotion_natural_sentiment":
        emo = df[df["emotion"].notna()]
        classes = sorted(emo["emotion"].unique())
        per = (n // 2) // len(classes)
        chosen = pd.concat([emo[emo["emotion"] == c].sample(min(per, int((emo["emotion"] == c).sum())),
                                                             random_state=seed) for c in classes])
        sent_all = df["sentiment"].fillna("<none>")
        share = sent_all.value_counts(normalize=True)
        have = chosen["sentiment"].fillna("<none>").value_counts()
        rest = df.drop(index=chosen.index)
        rest_sent = sent_all.loc[rest.index]
        parts = [chosen]
        for s, p in share.items():
            need = int(round(p * n)) - int(have.get(s, 0))
            pool = rest[rest_sent == s]
            if need > 0 and len(pool):
                parts.append(pool.sample(min(need, len(pool)), random_state=seed))
        return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if mode == "stratified":
        strata = df["emotion"].fillna("none") + "|" + df["sentiment"].fillna("none")
        out = df.groupby(strata, group_keys=False).sample(frac=n / len(df), random_state=seed)
    elif mode == "balanced_emotion":
        emo = df[df["emotion"].notna()]
        classes = sorted(emo["emotion"].unique())
        per = (n // 2) // len(classes)
        parts = [emo[emo["emotion"] == c].sample(min(per, int((emo["emotion"] == c).sum())), random_state=seed)
                 for c in classes]
        taken = sum(len(p) for p in parts)
        rest = df[df["emotion"].isna()]
        frac = min(1.0, (n - taken) / max(len(rest), 1))
        parts.append(rest.groupby(rest["sentiment"].fillna("none"), group_keys=False).sample(frac=frac, random_state=seed))
        out = pd.concat(parts)
    else:
        raise ValueError(f"unknown sampling mode {mode!r}")
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def length_sorted_batches(texts: list[str], batch_size: int) -> list[np.ndarray]:
    """Index batches ordered by text length (less padding => faster inference).
    Callers must scatter results back using the returned indices."""
    order = np.argsort([len(t) for t in texts], kind="stable")
    return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
