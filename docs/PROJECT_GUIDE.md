# Khmer Comment Emotion: project guide from scratch

Khmer Comment Emotion is a sentiment and emotion analyser for Khmer, English and mixed Khmer–English text. It is built into a customer-feedback dashboard called **Khmer Comment Emotion**. This guide explains the whole project in the order it was built: what each part does, which technology it uses, why each decision was made, and what was measured. Every number here comes from a real run on the hardware described in Section 2.

| | Link |
|---|---|
| Live app | https://sothearah-khmer-comment-emotion.hf.space/ (Space page: https://huggingface.co/spaces/sothearah/khmer-comment-emotion) |
| Model | https://huggingface.co/sothearah/khmer-comment-emotion |
| Status | **v0.1, English-trained preview.** The model reads Khmer, but it was trained and evaluated on English labels only. Khmer accuracy has not been measured yet. |

---

## 1. What the project does

You give Khmer Comment Emotion text. For every comment it returns:

| Output | Values |
|---|---|
| Sentiment | positive / neutral / negative, with a probability for each |
| Emotion | joy / sadness / anger / fear / surprise / stress / neutral, with a probability for each |
| Language | Khmer / English / mixed (detected from the script) |

**Khmer Comment Emotion** goes one step further: it turns hundreds of comments into a one-page report.

- **Inputs:** a YouTube link, pasted comments, a CSV/Excel export, or a single comment.
- **Report contents:**
  - headline numbers
  - the sentiment and emotion mix
  - **topics found automatically**, with a "Fix first" flag
  - the most negative comments, top praise and questions that need a reply
  - mood over time
  - downloadable CSV and HTML reports

**Who it is for:** shops, restaurants, online sellers and page admins who need to know what customers feel, about what, and what to fix first.

---

## 2. Constraints

The whole project was designed around these limits:

| Constraint | Consequence |
|---|---|
| ASUS Zenbook UX3404VA: Intel Core i7-13700H, **16 GB RAM**, Intel Iris Xe, **no NVIDIA GPU**, Windows 11 | All training runs on the **CPU**, which rules out full fine-tuning of large models |
| Local-first, no paid AI APIs | The model runs entirely on the laptop or inside the Hugging Face Space |
| Free Hugging Face account | Python apps (Gradio/Docker) on free CPU hardware need PRO; **ZeroGPU** is available instead |
| Target: the running app under **1 GB RAM** | This drove the vocabulary trimming and memory-mapping work (Section 8) |

---

## 3. Tech stack

| Layer | Technology |
|---|---|
| Language and environment | Python 3.12.10 in an isolated `.venv`, created with **uv** |
| Deep learning | **PyTorch** 2.15.0 (CPU build) locally; 2.13.0 on ZeroGPU, the highest version ZeroGPU supports |
| Model library | **Hugging Face Transformers** 5.24.1 |
| Efficient fine-tuning | **PEFT** 0.22.0 (LoRA) |
| Tokenizer runtime | **tokenizers** 0.23.3 (Rust; much lighter than loading through Transformers) |
| Data | pandas, pyarrow (Parquet), datasketch (MinHash near-duplicates), scikit-learn (splits, TF-IDF, k-means) |
| Weights format | **safetensors**, plus NumPy `.npy` for the memory-mapped embedding table |
| App | **Gradio** 6.32.0 with custom HTML/CSS (Inter and Noto Sans Khmer fonts) |
| Hosting | Hugging Face model repo + **Space on ZeroGPU** (A10G, shared) |
| External data API | **YouTube Data API v3** (official, API key stored as a Space secret) |
| Testing | pytest: **53 tests**, all passing |

The exact versions are pinned in [`requirements.txt`](../requirements.txt) and [`space_zero/requirements.txt`](../space_zero/requirements.txt).

---

## 4. Architecture

```text
                         ┌──────────────────────── Khmer Comment Emotion (Gradio app) ──────────────────────┐
 YouTube link ──► YouTube Data API ─┐                                                                       │
 Pasted lines ──────────────────────┼─► normalise text ─► detect language ─► CLASSIFY ─► INSIGHTS ─► report │
 CSV / Excel  ──► find text column ─┘                                            │            │            │
                                                                                 │            ├─ topics (TF-IDF + k-means)
                                                                                 │            ├─ "fix first" flag
                                                                                 │            ├─ most negative / praise / questions
                                                                                 │            ├─ mood over time
                                                                                 │            └─ CSV + HTML export
                                                                                 ▼
          text ─► SentencePiece tokenizer (trimmed: 102,204 tokens, Khmer + Latin + symbols)
                    ─► XLM-RoBERTa-base encoder (12 layers, hidden 768) with LoRA merged in
                    ─► mean pooling over real tokens ─► vector (768)
                          ├─► sentiment head: Dropout → Linear 768→768 → Tanh → Dropout → Linear 768→3
                          └─► emotion head:   Dropout → Linear 768→768 → Tanh → Dropout → Linear 768→7
```

**Why one encoder with two heads?** Sentiment and emotion both need a model that understands the text, so they share one encoder. Each task gets its own independent head. **Sentiment is never computed from emotion**, or the other way round. For example, surprise can be positive or negative.

---

## 5. How it was built: the workflow

The project followed a written specification, one phase at a time. The work was done with **Claude Code** as the coding assistant. Claude Code wrote the code, ran the experiments and reported the measured results; the training itself was done by PyTorch on the laptop. These working rules applied throughout:

1. **One phase at a time,** each reviewed before the next started.
2. **Measure before claiming.** No accuracy, speed or RAM figure was written down before it was measured, and estimates were labelled as estimates.
3. **Verify every step automatically:** unit tests, exact reload checks, bit-for-bit comparisons and leakage checks.
4. **Report failures honestly.** When something failed (a stalled download, a laptop going to sleep, int8 quantization breaking predictions), it was investigated, explained and fixed, not hidden.
5. **Leave decisions to the owner:** which datasets to use, which licences to accept, what to publish and under what name.

| Phase | Deliverable |
|---|---|
| 1. Environment | Verified CPU setup; the model loads, tokenizes Khmer, and its RAM and speed are measured |
| 2. Data | Reproducible cleaning, labelling and splitting pipeline, plus a quality report |
| 3. Baseline | Multi-task model, three baselines, metrics, tests |
| 4. LoRA | Trained adapter + heads, a smoke test, the 2k and 5k runs, reload checks |
| 5. Evaluation | One-time scoring on the untouched test split |
| 6–8. Deploy and optimise | Compact export under 1 GB, Hugging Face model repo, Space, Insights dashboard |

---

## 6. Phase by phase

### Phase 1: Environment and smoke test
**Goal:** prove that XLM-RoBERTa runs on this laptop before building anything.

- **Isolated environment.** Created `.venv` with uv and Python 3.12, with the CPU-only PyTorch wheel. The global Python was left untouched.
- **Model check.** Downloaded `FacebookAI/xlm-roberta-base`, pinned to revision `e73636d` and verified by SHA-256. Script: [`scripts/phase1_smoke_test.py`](../scripts/phase1_smoke_test.py).
- **Size.** 278,043,648 parameters, **69% of them in the 250,002-token word-embedding table**.
- **Tokenization.** Tested 11 Khmer, English and mixed sentences: **0 unknown tokens**, and every sentence round-trips exactly. One finding: XLM-R has only **1,965 Khmer tokens**, so uncommon Khmer words split into small pieces.
- **Memory and speed** (on AC power, "Best performance" mode):

  | Measurement | Result |
  |---|---|
  | RAM with the model loaded | ~1.7 GB |
  | One sentence | 59 ms |
  | Batch throughput | ~130 short texts/s |
  | LoRA training step (batch 8) | 5.4 examples/s, peak RAM 2.3 GB |

- **Lesson: power mode matters.** On battery with Windows' power-saving mode the same tests were **4–5× slower**. Speed is always measured on AC power.

### Phase 2: Dataset engineering
**Goal:** clean, honest training data with no leaks between splits.

- **Inspected before use.** Scripts: [`download_sources.py`](../training/src/download_sources.py), [`inspect_sources.py`](../training/src/inspect_sources.py).

  | Dataset | Decision |
  |---|---|
  | GoEmotions (English Reddit, Apache-2.0, human-labelled) | **used** |
  | dair-ai/emotion (machine-labelled, "research only", all lowercase "i feel…") | **excluded** |
  | Khmer Text_Emotional_kh | access requested; **pending** |
  | Khmer-Polarity | **no licence**, inspection only |

- **Label mapping** ([`label_mapping.py`](../training/src/label_mapping.py)):
  - **Emotion:** only same-name labels are mapped (joy→joy, sadness→sadness, …). Labels that don't fit, such as love or nervousness, are **not forced** into the 7 classes. Those rows simply have no emotion label.
  - **Sentiment:** GoEmotions has no sentiment labels, so **weak labels** are derived from its published polarity grouping. Ambiguous emotions (surprise, curiosity…) give no sentiment, and mixed polarities give none.
- **Partial labels.** A row may have a sentiment label, an emotion label, or both. Missing labels are skipped in the loss instead of being invented.
- **Cleaning** ([`preprocessing.py`](../training/src/preprocessing.py), [`build_dataset.py`](../training/src/build_dataset.py)):
  1. Unicode NFC normalisation, which keeps Khmer, emoji and zero-width spaces intact.
  2. Removed content-free rows, such as `[NAME].` or `:((`.
  3. Exact duplicates: one copy kept. Duplicates with conflicting labels: all copies removed.
  4. Near-duplicates found with MinHash (Jaccard ≥ 0.8) and kept together in one split.
- **Splits:** 80/10/10 with `StratifiedGroupKFold`. The automated leakage checks require **0** overlap and passed.

| Stage | Rows |
|---|---:|
| Loaded | 54,263 |
| Removed: no content / no usable label / conflicting duplicates / exact duplicates | 28 / 6,666 / 294 / 433 |
| **Final** (train / validation / test) | **46,842** (37,472 / 4,685 / 4,685) |

- **For Khmer:** a labelling guide ([`labeling_guide.md`](labeling_guide.md)) and a validator ([`validate_gold.py`](../training/src/validate_gold.py)) for a hand-labelled Khmer "gold" test set.

### Phase 3: Multi-task baseline
**Code:** [`model.py`](../training/src/model.py), [`data_loader.py`](../training/src/data_loader.py), [`metrics.py`](../training/src/metrics.py), [`baseline.py`](../training/src/baseline.py)

- **Mean pooling** instead of the first token: un-fine-tuned XLM-R's first token is a poor sentence summary.
- **Loss:** `total = w_s × CE(sentiment) + w_e × CE(emotion)`, where each CE averages only over rows that have that label. It never produces NaN.
- **Three baselines on validation:**

  | Baseline | Sentiment macro F1 | Emotion macro F1 |
  |---|---:|---:|
  | Majority class | 0.199 | 0.145 |
  | Pretrained encoder + untrained heads | 0.171 | 0.031 |
  | **Frozen encoder + trained heads** (1.19M parameters) | **0.672** | **0.562** |

- **Metrics:** accuracy, macro precision/recall/F1, per-class F1 and confusion matrices, overall and per language. Macro averages are taken over classes that have examples, and missing classes are listed instead of being hidden.

### Phase 4: LoRA fine-tuning
**Code:** [`lora.py`](../training/src/lora.py), [`train.py`](../training/src/train.py), [`lora_config.yaml`](../training/configs/lora_config.yaml)

- **What LoRA does.** It freezes the 278M original weights and adds small trainable matrices to the attention `query` and `value` layers: rank 8, alpha 16, dropout 0.1, across 24 modules. Both heads also train.
- **Size:** **1,483,786 trainable parameters (0.53%)**.
- **Settings:**
  - Batch 8 × gradient accumulation 2.
  - Learning rate 1e-4 for LoRA and 1e-3 for the heads. The heads start from random weights and need the faster rate.
  - Linear warm-up, gradient clipping.
  - The best epoch is chosen by validation mean(sentiment F1, emotion F1).
- **Checks on every run:** both task losses logged separately, peak RAM measured, and after training **the checkpoint is reloaded from disk and must reproduce identical outputs**.
- **Runs:**

  | Run | Training rows | Best validation score | Notes |
  |---|---:|---:|---|
  | Smoke test | 200 | — | Pipeline check, batch 1 × accumulation 4 |
  | 2k | 2,000 | 0.527 | **Sampling flaw:** neutral sentiment was only 8% of training (34% in validation) |
  | **5k** | 5,438 | **0.668** | Fixed sampling: emotion-balanced, sentiment at natural shares. 23.5 min, peak 2.3 GB RAM |

- **Lessons:**
  - The laptop went into standby mid-run, so the training script now asks Windows to stay awake.
  - Sampling matters more than you'd expect: fixing it lifted the score from 0.527 to 0.668.

### Phase 5: Final evaluation on the untouched test split
These scores are for the published 5k model, on 4,685 comments never used for training or for choosing the model:

| Task | Accuracy | Macro F1 | Per-class F1 |
|---|---:|---:|---|
| Sentiment (vs weak labels) | **0.717** | **0.696** | positive 0.808 · neutral 0.670 · negative 0.611 |
| Emotion (6 classes with examples) | **0.781** | **0.623** | joy 0.647 · sadness 0.636 · anger 0.490 · fear 0.575 · surprise 0.525 · neutral 0.865 · stress: no examples |

---

## 7. Making it small: from 2.4 GB to 837 MB of RAM

The target was a running app under 1 GB, **without changing a single prediction**. Each step was measured in a fresh process.

| Step | What it does | App peak RAM | Predictions |
|---|---|---:|---|
| Built at startup from the base model + LoRA | Downloads 1.1 GB and builds in memory | 2,426 MB | reference |
| Pre-built package, LoRA merged in | No `peft` needed at run time | 1,813 MB | max logit diff ~2e-4 (rounding) |
| **Vocabulary trimmed** 250,002 → 102,204 tokens | Keeps only tokens made of Khmer, Latin, symbol and emoji characters | 1,349 MB | **identical** for Khmer/English text |
| **Tokenizer trimmed too,** loaded with the Rust `tokenizers` library | The full tokenizer alone used 449 MB | 1,089 MB | identical on 47,826 of 47,856 dataset texts¹ |
| **Embedding table memory-mapped** from disk | Only the rows a text uses are loaded into RAM | **782 MB** (837 MB with Gradio) | **bit-identical** (0.0 difference on 4,690 texts) |

¹ The other 30: 29 texts contain characters from other scripts, which become `<unk>` by design, and 1 was a scoring tie with the same prediction.

**Why trimming is exact:** the tokenizer can only build a text's pieces from characters present in that text. So for Khmer, English or mixed text, every piece it could produce is one we kept.

**What was rejected: int8 quantization.** It reached 755 MB, but agreed with the full model on only **59% of sentiment and 53% of emotion predictions**, and its results changed depending on which other texts were in the batch. It was disabled rather than shipped. Code: [`quantize.py`](../training/src/quantize.py).

**Files:**
- [`vocab_trim.py`](../training/src/vocab_trim.py), [`export_model.py`](../training/src/export_model.py), [`runtime.py`](../training/src/runtime.py)
- [`scripts/make_compact.py`](../scripts/make_compact.py), [`scripts/measure_inference_ram.py`](../scripts/measure_inference_ram.py)

**Published model:** 165,133,066 parameters, about 634 MB on disk. No GPU needed.

---

## 8. Publishing and deployment

1. **Model repo:** `sothearah/khmer-comment-emotion`.
   - **Contents:** the ready-to-run `package/`, the LoRA checkpoint, the source code and a model card with honest metrics.
   - **Name:** renamed from `khmersense`, which was already another person's project name. The old URL redirects.
2. **Space:** `sothearah/khmer-comment-emotion`, a Gradio app on **ZeroGPU**.
   - **Why ZeroGPU:** free accounts can't run Gradio on CPU Spaces (the server returned `402 Payment Required`), but ZeroGPU is available on the free tier.
   - **PyTorch version:** ZeroGPU accepts PyTorch only up to 2.13.0, so the Space pins 2.13.0.
   - **Model loading:** the app downloads the model package from the model repo at startup, so nothing is uploaded twice.
3. **GPU quota.** Each visitor has a small daily ZeroGPU allowance, and the app reserves time from it before each run.
   - **The bug:** reserving 2–3 minutes per report exhausted the allowance.
   - **Fix 1:** reserve realistic times (30 s per report, 10 s per comment; real inference takes about 3 s).
   - **Fix 2:** an automatic **CPU fallback** with identical predictions when the GPU is busy or the allowance is used up.
4. **YouTube.** The official API key is stored as a **Space secret** by the owner's script ([`scripts/set_youtube_key.py`](../scripts/set_youtube_key.py)). The key is typed hidden and never written to disk or shared.

---

## 9. Khmer Comment Emotion: the dashboard logic

**Code:** [`space_zero/app.py`](../space_zero/app.py), [`insights.py`](../space_zero/insights.py), [`sources.py`](../space_zero/sources.py), [`style.css`](../space_zero/style.css)

| Feature | How it works |
|---|---|
| **YouTube input** | `commentThreads.list` fetches top-level comments, about 1 quota unit per 100 comments. Text, date and like count are kept; **author names are never collected**. |
| **CSV/Excel input** | Finds the text column by name (text, comment, review…) or by longest text. Date and likes columns are picked up when present. |
| **Topics** | Grouped by **shared words**: English words plus Khmer subword pieces from the model's own tokenizer (Khmer has no spaces), weighted with TF-IDF and clustered with k-means. The number of groups is k = √(n/3), kept between 2 and 8. Each topic is named by its most distinctive words. The model's own vectors aren't used, because they were tuned for sentiment and would group comments by mood instead of subject. |
| **"Fix first"** | The topic with the highest negative share × √size, if at least 40% of it is negative |
| **Most negative / Top praise** | Ranked by likes when available, otherwise by confidence |
| **Questions to answer** | A question mark or question words (Khmer and English), excluding rhetorical roll calls like "2026 anyone?" |
| **Mood over time** | Comment counts and % negative per day, or per week for spans longer than 60 days |
| **Exports** | A CSV with every comment and all class probabilities, plus a standalone HTML report |
| **Errors** | Shown as readable messages; full tracebacks go to the Space logs |

---

## 10. Known limitations (be honest about these)

1. **Khmer accuracy is unmeasured.** The model has never been trained or tested on labelled Khmer.
2. **Factual complaints are often labelled neutral.** For example, "Delivery took 50 minutes and the soup was cold" comes out neutral, because GoEmotions annotators marked emotion-free complaints as neutral.
3. **Sarcasm, jokes, nostalgia and bittersweet tone are often misread.** An independent review of a music video's comments confirmed this.
4. **`stress` is never predicted.** There are no training examples.
5. **Sentiment training labels are weak,** derived from emotion labels.
6. **Text in other scripts** (Thai, Chinese…) falls outside the trimmed vocabulary and is flagged.

**Root cause:** limitations 1–5 all come from the **training data**, not from the code or architecture.

---

## 11. Reproduce it

```powershell
# Environment
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# Phase 1: smoke test (model download, tokenization, RAM, speed)
.venv\Scripts\python.exe scripts\phase1_smoke_test.py

# Phase 2: data
.venv\Scripts\python.exe training\src\download_sources.py
.venv\Scripts\python.exe -I training\src\build_dataset.py

# Phase 3: baselines (validation split)
.venv\Scripts\python.exe -I training\src\baseline.py

# Phase 4: LoRA (smoke test, then 5k)
.venv\Scripts\python.exe -I training\src\train.py --smoke
.venv\Scripts\python.exe -I training\src\train.py --train-size 5000 --run-name lora_5k

# Export, compact package, final test evaluation, RAM
.venv\Scripts\python.exe -I training\src\export_model.py --checkpoint training/outputs/lora_runs/lora_5k/best --out models/khmersense-lora --trim khmer_ascii
.venv\Scripts\python.exe -I scripts\make_compact.py models/khmersense-lora models/khmersense-compact
.venv\Scripts\python.exe -I scripts\compare_packages.py models/khmersense-compact --split test
.venv\Scripts\python.exe -I scripts\measure_inference_ram.py models/khmersense-compact --with-gradio

# Tests
.venv\Scripts\python.exe -m pytest training\tests -q
```

**Before training:**
- Plug in the charger and set Windows to "Best performance". Battery mode is several times slower.
- Keep the laptop lid open.

---

## 12. Repository map

```text
KhmerSense/
├── training/
│   ├── configs/            baseline.yaml, lora_config.yaml
│   ├── src/                data pipeline, model, LoRA, training, metrics, export, trimming, runtime
│   ├── tests/              53 unit tests
│   ├── data/               raw / processed / splits / reports (data is git-ignored)
│   └── outputs/            checkpoints and caches (git-ignored)
├── models/                 exported packages (git-ignored)
├── scripts/                smoke test, compact package, RAM and accuracy tools, Space and YouTube helpers
├── space_zero/             the live Khmer Comment Emotion app (Gradio + ZeroGPU)
├── hf_model/               contents of the Hugging Face model repo
├── evaluation/             baseline, LoRA, test and RAM reports (JSON / CSV / Markdown)
└── docs/                   this guide, architecture, dataset docs, labelling guide
```

---

## 13. What's next

1. **Khmer gold set.** Label 150–300 real Khmer and mixed comments, following [`labeling_guide.md`](labeling_guide.md). This gives the first real Khmer score.
2. **Better training data:**
   - review-style English with real sentiment labels, so complaints are labelled negative
   - machine-translated Khmer for training only
   - the Khmer emotion dataset if access is approved, which also provides `stress`
3. **v0.2:** retrain, then report Khmer, English and mixed scores separately.
4. **New features:**
   - word highlighting (which words drove a prediction)
   - "not sure" answers backed by calibrated confidence
   - a user-feedback loop that grows the Khmer dataset
   - a proper int8 version through ONNX Runtime
