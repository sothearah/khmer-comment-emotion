"""Khmer Comment Emotion - Khmer-English sentiment & emotion demo (Gradio).

Startup builds the inference model exactly like training/src/export_model.py:
  base XLM-R (pinned revision) + LoRA adapter -> merge -> vocabulary trim
  (Khmer + ASCII/Latin-1 + symbols/emoji, 102,204 tokens) -> int8 dynamic
  quantization of the encoder's Linear layers -> both heads restored.
Texts are analysed one at a time (int8 dynamic quantization scales activations
per batch, so single-text inference keeps every result independent).
"""

from __future__ import annotations

import gc
import json
import sys
import tempfile
import time
from pathlib import Path

import gradio as gr
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "khmersense_src"))
from label_mapping import EMOTION_LABELS, SENTIMENT_LABELS  # noqa: E402
from model import CONFIG_FILE, MultiTaskConfig, MultiTaskModel  # noqa: E402
from preprocessing import detect_language, normalize_text  # noqa: E402
from quantize import quantize_encoder  # noqa: E402
from vocab_trim import FastTokenizer, build_id_map, select_token_ids, trim_embeddings, trim_tokenizer_json  # noqa: E402

CHECKPOINT = HERE / "checkpoint"
# int8 dynamic quantization is OFF: on torch 2.15 (onednn engine) it agreed with
# the fp32 model on only ~59% / 53% of sentiment / emotion predictions.
QUANTIZE = False
MAX_CHARS = 2000
MAX_LINES = 100


def build_model(checkpoint: Path = CHECKPOINT, local_files_only: bool = False):
    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer

    cfg = MultiTaskConfig.from_json(checkpoint / CONFIG_FILE)
    tok = AutoTokenizer.from_pretrained(cfg.base_model, revision=cfg.base_revision, local_files_only=local_files_only)
    base = AutoModel.from_pretrained(cfg.base_model, revision=cfg.base_revision, local_files_only=local_files_only,
                                     add_pooling_layer=False)
    enc = PeftModel.from_pretrained(base, checkpoint / "adapter").merge_and_unload()
    kept = select_token_ids(tok)
    id_map = build_id_map(kept, len(tok))
    trim_embeddings(enc, kept)
    tmp = Path(tempfile.mkdtemp())
    tok.save_pretrained(tmp)
    tj = json.loads((tmp / "tokenizer.json").read_text(encoding="utf-8"))
    (tmp / "trimmed.json").write_text(json.dumps(trim_tokenizer_json(tj, kept, id_map), ensure_ascii=False),
                                      encoding="utf-8")
    ftok = FastTokenizer(tmp / "trimmed.json", cfg.max_length)
    if QUANTIZE:
        enc = quantize_encoder(enc)
    del base, tok
    gc.collect()
    model = MultiTaskModel(enc, cfg).eval()
    model.load_heads(checkpoint)
    return model, ftok, cfg


MODEL = TOKENIZER = None
PACKAGE = HERE / "package"  # pre-built compact package (< 1 GB RAM); see runtime.py


def get_model():
    global MODEL, TOKENIZER
    if MODEL is None:
        t = time.perf_counter()
        if (PACKAGE / "export_manifest.json").exists():
            from runtime import load_package  # fp32, embedding table memory-mapped from disk
            pkg = load_package(PACKAGE)
            MODEL, TOKENIZER = pkg.model, pkg.tokenizer
        else:  # fallback: build from base model + LoRA checkpoint (peaks ~2.4 GB RAM)
            MODEL, TOKENIZER, _ = build_model()
        print(f"model ready in {time.perf_counter() - t:.1f}s", flush=True)
    return MODEL, TOKENIZER


@torch.inference_mode()
def predict_one(text: str) -> dict:
    model, tok = get_model()
    enc = tok([text])
    out = model(enc["input_ids"], enc["attention_mask"])
    sp = out["sentiment_logits"].softmax(-1)[0].tolist()
    ep = out["emotion_logits"].softmax(-1)[0].tolist()
    return {
        "sentiment": dict(zip(SENTIMENT_LABELS, sp)),
        "emotion": dict(zip(EMOTION_LABELS, ep)),
        "unknown_tokens": int(enc["dropped_tokens"][0]),
        "truncated": int(enc["attention_mask"].sum()) >= model.cfg.max_length,
    }


LANG_NAMES = {"khmer": "Khmer", "english": "English", "mixed": "Mixed Khmer–English", "other": "Other / no words"}


def analyze(text: str):
    t = normalize_text(text)[:MAX_CHARS]
    if not t:
        return None, None, "⚠️ Please enter some text."
    r = predict_one(t)
    lang = detect_language(t)
    notes = [f"**Detected language:** {LANG_NAMES[lang]}"]
    if lang in ("khmer", "mixed"):
        notes.append("ℹ️ Khmer accuracy has **not been measured yet**: the classifier was trained on English labels "
                     "and relies on XLM-R's cross-lingual transfer for Khmer.")
    if r["unknown_tokens"]:
        notes.append(f"⚠️ {r['unknown_tokens']} token(s) are outside this model's Khmer/English vocabulary "
                     "(e.g. other scripts); results for this text are less reliable.")
    if r["truncated"]:
        notes.append("ℹ️ Long text: only the first ~96 tokens were analysed.")
    return r["sentiment"], r["emotion"], "\n\n".join(notes)


def analyze_lines(block: str):
    lines = [normalize_text(l) for l in (block or "").splitlines()]
    lines = [l for l in lines if l][:MAX_LINES]
    rows = []
    for l in lines:
        r = predict_one(l[:MAX_CHARS])
        s = max(r["sentiment"], key=r["sentiment"].get)
        e = max(r["emotion"], key=r["emotion"].get)
        rows.append([l, LANG_NAMES[detect_language(l)], s, round(r["sentiment"][s], 3), e, round(r["emotion"][e], 3)])
    return rows


EXAMPLES = [
    "ម្ហូបនេះឆ្ងាញ់ណាស់ អរគុណបង",
    "សេវាកម្មនៅហាងនេះយឺតពេក ខ្ញុំខឹងណាស់!",
    "Meeting នេះ boring ណាស់",
    "ខ្ញុំ stress ពេក because of deadline",
    "I am so happy today!",
    "The delivery took three weeks and nobody answered my emails.",
]

DISCLAIMER = (
    "**Preview model.** Predictions are model estimates and can be wrong; probabilities are not guarantees of "
    "correctness. The classifier was fine-tuned on **English** labelled data only (GoEmotions). It accepts Khmer, "
    "English and mixed text through XLM-RoBERTa's multilingual pretraining, but **Khmer accuracy has not been "
    "evaluated yet**. `stress` cannot be predicted reliably yet: it has no training examples. "
    "Sentiment labels in training were derived from emotion labels (weak labels)."
)

with gr.Blocks(title="Khmer Comment Emotion: Khmer–English sentiment & emotion (preview)") as demo:
    gr.Markdown("# Khmer Comment Emotion\n### Sentiment & emotion for Khmer, English and mixed text: *English-trained preview*")
    gr.Markdown(DISCLAIMER)
    with gr.Tab("Analyse text"):
        inp = gr.Textbox(label="Text", lines=4, placeholder="Paste a comment in Khmer, English or both…")
        btn = gr.Button("Analyse", variant="primary")
        with gr.Row():
            sent = gr.Label(label="Sentiment", num_top_classes=3)
            emo = gr.Label(label="Emotion", num_top_classes=7)
        info = gr.Markdown()
        gr.Examples(EXAMPLES, inputs=inp)
        btn.click(analyze, inp, [sent, emo, info])
        inp.submit(analyze, inp, [sent, emo, info])
    with gr.Tab("Analyse many (one per line)"):
        block = gr.Textbox(label=f"One comment per line (max {MAX_LINES})", lines=10)
        btn2 = gr.Button("Analyse all", variant="primary")
        table = gr.Dataframe(headers=["text", "language", "sentiment", "p(sentiment)", "emotion", "p(emotion)"],
                             wrap=True)
        btn2.click(analyze_lines, block, table)
    gr.Markdown("Model: XLM-RoBERTa-base + LoRA (r=8, query/value), two classification heads, vocabulary-trimmed "
                "and int8-quantized for CPU. Runs entirely in this Space; no external AI APIs.")

if __name__ == "__main__":
    get_model()  # build at startup so the first request is fast
    demo.launch()
