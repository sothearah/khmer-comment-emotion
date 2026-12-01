# Dataset documentation

Status: **Phase 2, v1 (English GoEmotions only).** The Khmer sources are pending access approval, and the hand-labelled Khmer gold set is not yet collected. Until both exist, **the model cannot be evaluated on Khmer or mixed text.**

Exact counts live in the generated report [`training/data/reports/data_preparation_report.md`](../training/data/reports/data_preparation_report.md), so they are never copied here by hand.

## 1. Sources

| Source | Revision | License (as the publisher states it) | Status in v1 |
|---|---|---|---|
| [google-research-datasets/go_emotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) (`simplified`) | `add4922` | Apache-2.0; the text is Reddit comments | **Used** |
| [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) | `cab853a` | "Educational and research purposes only"; labels machine-generated | **Excluded** (decision 2026-11-30) |
| [phonsobon/Text_Emotional_kh](https://huggingface.co/datasets/phonsobon/Text_Emotional_kh) | `53ca799` | Apache-2.0 | Gated, access pending; will be inspected before use |
| [rinabuoy/Khmer-Polarity](https://huggingface.co/datasets/rinabuoy/Khmer-Polarity) | `a7862d6` | **None stated** | Gated, access pending; inspection only |
| Project gold set (hand-labelled) | — | Own labels on third-party public comments; kept local | Not yet collected; see [labeling_guide.md](labeling_guide.md) |

Every download is pinned to a revision. Retrieval time and file SHA-256 checksums are recorded in `training/data/raw/manifest.json`. Reproduce with:

```powershell
.venv\Scripts\python.exe training\src\download_sources.py
.venv\Scripts\python.exe -I training\src\build_dataset.py
```

### Why dair-ai/emotion is excluded

- Its labels were machine-generated.
- Its license restricts use to education and research.
- All of its text is lowercased, has no punctuation, and is dominated by an "i feel …" template. The model would learn that style rather than emotion.
- It has no `neutral` or `stress` class, and spot checks found visibly wrong labels.

### Concerns to verify for the Khmer sources

- **Text_Emotional_kh:** the card claims 4,185,090 rows but is tagged "10K–100K". It gives no provenance and no annotation method. Once accessible, check it for duplication, templated or synthetic text, and label quality before use.
- **Khmer-Polarity:** it has no license, no card, and only a `text` column.

## 2. Schema

Each row has the following columns:

| Column | Meaning |
|---|---|
| `uid` | `<source>:<source_id>` |
| `source`, `source_id`, `source_split` | Where the row came from |
| `text` | Normalized text (see section 4) |
| `language` | `khmer` / `english` / `mixed` / `other`, detected by script |
| `sentiment`, `sentiment_source` | `positive` / `neutral` / `negative` or empty, plus provenance |
| `emotion`, `emotion_source` | One of the 7 target emotions or empty, plus provenance |
| `source_labels` | The original labels, kept for auditing |
| `group_id` | Near-duplicate cluster id |
| `split` | `train` / `validation` / `test` |

**Partial labels.** A row may have a sentiment label, an emotion label, or both. A missing label is stored as empty, and training must mask it out of that task's loss. This avoids inventing labels to fill gaps.

**Label provenance values:**

- `human`: assigned by human annotators in the source dataset.
- `weak_from_goemotions_emotion`: a rule-derived sentiment label. This is **not** a human sentiment judgment.
- `gold_handlabelled`: the project's own hand labels.

## 3. Label mapping

### Emotion (GoEmotions → target)

Only same-name labels on **single-label** examples are mapped:

| GoEmotions | Target |
|---|---|
| joy | joy |
| sadness | sadness |
| anger | anger |
| fear | fear |
| surprise | surprise |
| neutral | neutral |

Every other GoEmotions label is **not forced** into the taxonomy. That includes love, amusement, grief, annoyance and nervousness. Such examples get no emotion label, and the reason is recorded. Multi-label examples also get no emotion label. Two choices deserve a note:

- `nervousness` is **not** mapped to `stress`. Raters agreed on it only 13% of the time, and the two are different concepts.
- `grief` is not mapped to `sadness`, and `annoyance` is not mapped to `anger`. These are judgment calls that could be tested later as a documented experiment.

**Result:** GoEmotions provides **no `stress` examples.** Stress must come from Khmer sources or the gold set.

### Weak sentiment (decision 2026-11-30, option b)

GoEmotions has no sentiment annotation. Weak sentiment labels are derived from the polarity grouping published with GoEmotions (Demszky et al., 2020):

- **Positive:** admiration, amusement, approval, caring, desire, excitement, gratitude, joy, love, optimism, pride, relief.
- **Negative:** anger, annoyance, disappointment, disapproval, disgust, embarrassment, fear, grief, nervousness, remorse, sadness.
- **Ambiguous:** confusion, curiosity, realization, surprise.
- **Neutral:** neutral.

Rules:

1. Ambiguous emotions contribute nothing. For example, `surprise` alone gives **no** sentiment, so surprise is never assumed to be positive or negative.
2. If the remaining polarities disagree (for example joy + sadness), no sentiment is assigned.
3. If `neutral` appears together with an emotion, no sentiment is assigned.

These labels are **weak**: they are derived from emotion. Sentiment metrics on English GoEmotions therefore measure agreement with this rule, not with human sentiment judgments. They must be reported separately from gold-set results.

## 4. Cleaning

1. **Normalize text** conservatively: Unicode NFC (not NFKC), control characters removed, whitespace collapsed. Khmer text, Khmer punctuation, zero-width separators and emoji are preserved.
2. **Drop empty and content-free rows**, meaning rows with no letters or emoji once placeholders are removed, such as `[NAME]. [NAME].` or `:((`.
3. **Drop rows with no target label** for either task. The dropped source labels are reported.
4. **Remove exact duplicates** using a matching key that ignores case, punctuation, zero-width characters and placeholders. If the copies have conflicting labels, **all** copies are dropped and examples are reported. Otherwise one copy is kept.
5. **Group near-duplicates.** Character 5-gram MinHash with Jaccard ≥ 0.8 builds groups. Groups are kept, but each group always stays within a single split.

GoEmotions' `[NAME]` and `[RELIGION]` anonymization placeholders are kept in the text.

## 5. Splits

- 80 / 10 / 10, using `StratifiedGroupKFold` with seed 42.
- Stratified on emotion | sentiment | language, and grouped by near-duplicate cluster.
- GoEmotions' official splits are pooled and re-split, because the official splits shared 94 near-identical texts.
- Automated checks assert **zero** exact-duplicate and near-duplicate overlap between splits. The pipeline fails if any is found.
- The test split must not be used for training or model selection.

## 6. Known limitations (v1)

- **English only so far.** There are no Khmer or mixed rows yet.
- **Heavy imbalance.** `neutral` dominates the emotion labels, and `fear` is the rarest class. Class weighting or sampling is decided at training time.
- **Sentiment labels are weak.** The English sentiment labels are rule-derived, not human.
- **Domain.** GoEmotions is Reddit text, mostly US-centric, and contains profanity.
- **Label noise.** GoEmotions rater agreement is modest: for joy, sadness, anger, fear and surprise, only about 31–36% of comments that one rater tagged received a second agreeing vote.
- **Language detection is script-based:**
  - Romanized Khmer ("khnhom sabay") is labelled `english`.
  - A single English loanword inside Khmer text makes it `mixed`.
