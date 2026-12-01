---
title: Khmer Comment Emotion
emoji: 🐢
colorFrom: pink
colorTo: green
sdk: gradio
sdk_version: 6.32.0
python_version: '3.12'
app_file: app.py
pinned: false
license: mit
short_description: Khmer–English sentiment & emotion analysis
models:
  - sothearah/khmer-comment-emotion
---

# Khmer Comment Emotion (preview)

Paste Khmer, English or mixed Khmer–English text. You get back:

- **Sentiment:** positive / neutral / negative
- **Emotion:** joy / sadness / anger / fear / surprise / stress / neutral
- **Detected language**

Every class comes with a probability.

**Model:** [sothearah/khmer-comment-emotion](https://huggingface.co/sothearah/khmer-comment-emotion) (XLM-RoBERTa-base + LoRA).

⚠️ **This is an English-trained preview.**

- The classifier was fine-tuned on English labelled data only.
- Khmer accuracy has not been measured yet.
- Predictions are estimates and can be wrong.

See the model card for metrics and limitations.
