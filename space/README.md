---
title: KhmerSense
emoji: 💬
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Khmer-English sentiment & emotion (English-trained preview)
models:
  - FacebookAI/xlm-roberta-base
datasets:
  - google-research-datasets/go_emotions
---

# KhmerSense: Khmer–English sentiment & emotion (preview)

Paste Khmer, English or mixed Khmer–English text. You get back:

- **Sentiment:** positive / neutral / negative, with probabilities
- **Emotion:** joy / sadness / anger / fear / surprise / stress / neutral, with probabilities
- **Detected language:** Khmer / English / mixed

## ⚠️ Status: English-trained preview

- The classifier was fine-tuned on **English labelled data only** (GoEmotions, Reddit comments).
- Khmer input works through XLM-RoBERTa's multilingual pretraining (cross-lingual transfer), but **Khmer accuracy has not been measured yet**. Spot checks show clear Khmer errors.
- **`stress` has no training examples yet,** so it is effectively never predicted.
- **Sentiment training labels are weak labels** derived from GoEmotions emotion labels, not human sentiment judgments.
- **Probabilities are model estimates, not guarantees of correctness.**

A Khmer-labelled version is in progress.

## Model

- **Base model:** `FacebookAI/xlm-roberta-base` (revision `e73636d`).
- **Fine-tuning:** LoRA adapters (r=8, alpha=16, on attention query/value), plus two classification heads (sentiment and emotion) on a mean-pooled shared encoder.
- **Trainable parameters:** 1.48M (0.53% of the model).
- **CPU optimizations (exact or measured):**
  - LoRA is merged into the weights.
  - The vocabulary is trimmed to Khmer + Latin + symbol/emoji tokens: 102,204 of 250,002. Outputs are identical for Khmer and English text.
  - Encoder linear layers use int8 dynamic quantization.
- **Runs entirely inside this Space.** No external AI APIs.

## Evaluation

The results below are on the GoEmotions-derived **English validation split** (4,685 comments). That split was also used to choose the best epoch, so the numbers are optimistic. There is no Khmer evaluation yet.

| Version | Sentiment macro F1 | Emotion macro F1 |
|---|---:|---:|
| v0.1 (LoRA, 2k training examples) | 0.576 | 0.478 |

Emotion macro F1 is averaged over the 6 classes that have support; `stress` has none.

## Limitations

- **Domain:** English Reddit comments (US-centric; contains profanity).
- **Other scripts:** text in Thai, Chinese and similar scripts falls outside the trimmed vocabulary. The app flags such inputs.
- **Length:** only the first ~96 tokens of long texts are analysed.
