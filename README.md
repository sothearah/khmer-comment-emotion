# Khmer Comment Emotion

Sentiment and emotion analysis for **Khmer, English and mixed Khmer–English** comments, plus a customer-feedback dashboard that turns hundreds of comments into a one-page report.

| | |
|---|---|
| **Live app** | [huggingface.co/spaces/sothearah/khmer-comment-emotion](https://huggingface.co/spaces/sothearah/khmer-comment-emotion) |
| **Model** | [huggingface.co/sothearah/khmer-comment-emotion](https://huggingface.co/sothearah/khmer-comment-emotion) |
| **Status** | v0.1, English-trained preview. The model reads Khmer, but Khmer accuracy has not been measured yet. |

## What it does

For each comment the model returns:

| Output | Classes |
|---|---|
| Sentiment | positive · neutral · negative |
| Emotion | joy · sadness · anger · fear · surprise · stress · neutral |
| Language | Khmer · English · mixed (detected from the script) |

Every class comes with a probability.

The dashboard ([`space_zero/`](space_zero/)) accepts a **YouTube link, pasted comments, a CSV/Excel file or a single comment**, and produces:

- headline numbers and the sentiment/emotion mix
- topics found automatically (TF-IDF + k-means), with a **"Fix first"** flag on the most negative one
- the most negative comments, top praise, and questions that need a reply
- mood over time
- downloadable CSV and HTML reports

## How it works

```text
text ─► trimmed SentencePiece tokenizer (102,204 tokens: Khmer + Latin + symbols)
     ─► XLM-RoBERTa-base encoder with LoRA merged in
     ─► mean pooling ─► 768-d vector
           ├─► sentiment head ─► 3 classes
           └─► emotion head   ─► 7 classes
```

- **One shared encoder, two independent heads.** Sentiment is never derived from emotion.
- **LoRA fine-tuning** (r=8, α=16, on attention query/value): 1.48M trainable parameters (0.53%), trained on CPU only in about 23 minutes.
- **Under 1 GB RAM at run time.** The vocabulary is trimmed to Khmer/Latin/symbol tokens and the embedding table is memory-mapped from disk. The app peaks at **837 MB** with predictions bit-identical to the full model.

## Results

On the untouched English test split (4,685 GoEmotions comments):

| Task | Accuracy | Macro F1 |
|---|---:|---:|
| Sentiment (vs weak labels) | 0.717 | 0.696 |
| Emotion (6 classes with examples) | 0.781 | 0.623 |

Full reports are in [`evaluation/`](evaluation/).

## Known limitations

- **Trained on English only** (GoEmotions). Khmer accuracy is unmeasured.
- Sentiment training labels are **weak labels** derived from emotion labels.
- `stress` has no training examples, so it is effectively never predicted.
- Factual complaints are often labelled neutral; sarcasm and bittersweet tone are often misread.
- Text in other scripts (Thai, Chinese…) falls outside the trimmed vocabulary and is flagged.

## Repository layout

```text
training/      data pipeline, model, LoRA training, metrics, export, trimming, tests
scripts/       smoke test, compact-package builder, RAM/accuracy tools, Space helpers
space_zero/    the live dashboard app (Gradio on ZeroGPU)
space/         earlier single-comment demo Space
hf_model/      contents of the Hugging Face model repo (model card, loader code)
evaluation/    baseline, LoRA, test-set and RAM reports
docs/          project guide, architecture, dataset docs, Khmer labelling guide
```

Datasets, checkpoints and exported model packages are git-ignored; the ready-to-run model lives on Hugging Face.

## Quick start

### Run the dashboard locally

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r space_zero/requirements.txt gradio
.venv\Scripts\python.exe space_zero\app.py
```

The app downloads the model package from Hugging Face on first start. YouTube input needs a YouTube Data API v3 key in the `YOUTUBE_API_KEY` environment variable.

### Reproduce training

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

.venv\Scripts\python.exe training\src\download_sources.py
.venv\Scripts\python.exe -I training\src\build_dataset.py
.venv\Scripts\python.exe -I training\src\train.py --train-size 5000 --run-name lora_5k

.venv\Scripts\python.exe -m pytest training\tests -q
```

The full step-by-step pipeline (baselines, export, compaction, evaluation, RAM measurement) is in [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md#11-reproduce-it).

## Documentation

- [Project guide](docs/PROJECT_GUIDE.md): every phase, decision and measurement
- [Architecture](docs/architecture.md)
- [Dataset](docs/dataset.md)
- [Khmer labelling guide](docs/labeling_guide.md)

## Roadmap

1. Hand-label 150–300 Khmer and mixed comments for the first real Khmer score.
2. Add review-style data with real sentiment labels, and Khmer training data.
3. v0.2: retrain and report Khmer, English and mixed scores separately.

## Credits and licences

- Base model: [XLM-RoBERTa base](https://huggingface.co/FacebookAI/xlm-roberta-base) (MIT)
- Training data: [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) (Apache-2.0)
- The published model is released under Apache-2.0.
