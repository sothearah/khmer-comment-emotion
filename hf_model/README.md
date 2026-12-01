---
license: apache-2.0
language:
  - km
  - en
base_model: FacebookAI/xlm-roberta-base
library_name: peft
pipeline_tag: text-classification
datasets:
  - google-research-datasets/go_emotions
tags:
  - sentiment-analysis
  - emotion-classification
  - khmer
  - multilingual
  - lora
  - xlm-roberta
  - multi-task
---

# Khmer Comment Emotion v0.1: Khmer–English sentiment & emotion (English-trained preview)

Khmer Comment Emotion is a multi-task classifier for Khmer, English and mixed Khmer–English text. One shared XLM-RoBERTa encoder, adapted with LoRA, feeds two independent heads:

- **Sentiment:** positive / neutral / negative
- **Emotion:** joy / sadness / anger / fear / surprise / stress / neutral

## ⚠️ Read this first

- **Trained on English only.** The heads and the LoRA adapter were trained on **English** labelled data only (GoEmotions).
- **Khmer accuracy is unknown.** Khmer input is read through XLM-RoBERTa's multilingual pretraining (cross-lingual transfer), but Khmer accuracy has **not been measured**. Spot checks show clear Khmer mistakes; for example, an angry Khmer complaint about slow service was classified as positive. A version trained with Khmer labels is in progress.
- **Sentiment training labels are weak labels,** derived from GoEmotions emotion labels by rule. They are not human sentiment judgments.
- **`stress` had no training examples,** so it is effectively never predicted.
- **Outputs are model estimates;** probabilities are not guarantees of correctness.

## Results (English, GoEmotions-derived splits)

**Test split** (4,685 comments). The test split was never used for training or model selection.

| Task | Accuracy | Macro F1 |
|---|---:|---:|
| Sentiment (vs weak labels) | 0.717 | 0.696 |
| Emotion (6 classes with support) | 0.781 | 0.623 |

**Per-class test F1:**

| Sentiment | F1 |
|---|---:|
| positive | 0.808 |
| neutral | 0.670 |
| negative | 0.611 |

| Emotion | F1 |
|---|---:|
| joy | 0.647 |
| sadness | 0.636 |
| anger | 0.490 |
| fear | 0.575 |
| surprise | 0.525 |
| neutral | 0.865 |
| stress | no examples |

**Validation split** comparison. The best epoch was chosen on this split.

| Model | Sentiment macro F1 | Emotion macro F1 |
|---|---:|---:|
| Majority class | 0.199 | 0.145 |
| Pretrained encoder, untrained heads | 0.171 | 0.031 |
| Frozen encoder + trained heads (37k examples) | 0.672 | 0.562 |
| **LoRA, this model (5,438 examples, epoch 3)** | **0.693** | **0.642** |

Results for Khmer and for mixed Khmer–English text are **not available** yet.

## Model details

- **Base model:** `FacebookAI/xlm-roberta-base`, revision `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089`.
- **LoRA:** r=8, alpha=16, dropout 0.1, on attention `query`/`value` (24 modules).
- **Trainable parameters:** 1,483,786 (0.53%).
- **Pooling and heads:** mean pooling over non-padding tokens. Each head is Dropout → Linear 768→768 → Tanh → Dropout → Linear.
- **Loss:** cross-entropy for sentiment plus cross-entropy for emotion. Missing labels are masked out per task.
- **Training data:** 5,438 GoEmotions rows, emotion-balanced with sentiment kept at natural shares. 3 epochs, batch 8 × accumulation 2, learning rate 1e-4 (LoRA) and 1e-3 (heads). CPU-only training (Intel i7-13700H, 16 GB RAM), about 23 minutes, peak RAM 2.3 GB.
- **Data cleaning:** exact and near-duplicate removal, and leakage checks between splits (zero overlap).

## Files

| File | Contents |
|---|---|
| `package/` | **Ready-to-run model** (LoRA merged, vocabulary trimmed, fp32): `encoder/encoder_rest.safetensors`, `encoder/word_embeddings.npy`, both heads, and the trimmed `tokenizer.json`. About 634 MB. |
| `checkpoint/adapter/` | PEFT LoRA adapter (needs the base model above) |
| `checkpoint/heads.safetensors` | Both classification heads |
| `checkpoint/khmersense_config.json` | Label order, pooling, base model id and revision |
| `khmersense_src/` | Model, preprocessing, vocabulary-trimming code |
| `app.py`, `requirements.txt` | Local Gradio demo |

## Use

```bash
git clone https://huggingface.co/sothearah/khmer-comment-emotion
cd khmer-comment-emotion
pip install -r requirements.txt gradio
python app.py        # opens a local web demo
```

`app.py` loads the ready-made model in `package/`, so it does **not** download the 1.1 GB base model.

**Hardware needed (measured on Windows 11, Intel i7-13700H):**

| | |
|---|---|
| RAM | **837 MB peak** for the whole demo app (Python + PyTorch + Gradio + model), measured over 36 predictions |
| Disk | ~640 MB for this repo, plus ~1.2 GB for the Python packages (PyTorch CPU is ~520 MB) |
| GPU | Not needed |
| Speed | About 20 ms per text on AC power; slower in battery-saver mode |

**How it stays under 1 GB with identical outputs:**

- **LoRA merged into the weights,** so `peft` isn't needed at run time.
- **Vocabulary trimmed** to Khmer, Latin and symbol/emoji tokens (102,204 of 250,002), with a trimmed `tokenizer.json`. Outputs are identical for Khmer and English text. Text in other scripts falls outside the vocabulary and is flagged.
- **Embedding table memory-mapped from disk:** each text only reads the rows it uses. The packaged model reproduces the unmerged LoRA model's predictions, verified bit-for-bit (max logit difference 0.0) on 4,690 validation texts.

> An int8-quantized variant fit in 755 MB but changed about 40–47% of predictions on torch 2.15 (`onednn`), so it is **not used**.

## Limitations

- **Domain:** English Reddit comments (US-centric, includes profanity). This is not Khmer social-media text.
- **Language detection is script-based:** romanized Khmer is treated as English.
- **Other scripts:** text in Thai, Chinese and similar scripts falls outside the trimmed vocabulary, and the app flags it.
- **Length:** only the first ~96 tokens are analysed.

## Data and licenses

- **Base model:** XLM-RoBERTa (MIT).
- **Training data:** GoEmotions (Apache-2.0; Reddit text).
- **Released under:** Apache-2.0.
