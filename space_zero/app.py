"""Khmer Comment Emotion - customer feedback dashboard for Khmer, English and mixed comments.

Model: sothearah/khmer-comment-emotion (XLM-R + LoRA, sentiment + emotion heads; loaded
as a ready-made package, outputs identical to the trained model). On a ZeroGPU
Space the classifier runs on the GPU inside @spaces.GPU; analytics run on CPU.
"""

from __future__ import annotations

import html
import json
import os
import sys
import time
from pathlib import Path

import gradio as gr
import pandas as pd
import torch

try:  # ZeroGPU helper; no-op elsewhere
    import spaces
    gpu = spaces.GPU
except ImportError:
    def gpu(fn=None, **_):
        return fn if fn is not None else (lambda f: f)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "khmersense_src"))
sys.path.insert(0, str(HERE))
import insights  # noqa: E402
import sources  # noqa: E402
from label_mapping import EMOTION_LABELS, SENTIMENT_LABELS  # noqa: E402
from preprocessing import detect_language, normalize_text  # noqa: E402
from runtime import load_package  # noqa: E402

MODEL_REPO = "sothearah/khmer-comment-emotion"
MAX_CHARS = 2000
MAX_ROWS = 1000
ON_ZEROGPU = bool(os.environ.get("SPACES_ZERO_GPU"))
DEVICE = "cuda" if (ON_ZEROGPU or torch.cuda.is_available()) else "cpu"
YT_READY = bool(os.environ.get("YOUTUBE_API_KEY"))


def package_dir() -> Path:
    local = os.environ.get("KHMER_COMMENT_EMOTION_PACKAGE")
    if local:
        return Path(local)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(MODEL_REPO, allow_patterns=["package/*"])) / "package"


t0 = time.perf_counter()
PKG = load_package(package_dir())
MODEL, TOKENIZER = PKG.model, PKG.tokenizer
MODEL.to(DEVICE)
print(f"model ready on {DEVICE} in {time.perf_counter() - t0:.1f}s (ZeroGPU={ON_ZEROGPU}, YouTube={YT_READY})", flush=True)


def norm(t: str) -> str:
    return normalize_text(t)[:MAX_CHARS]


# ------------------------------------------------------------------ inference
@torch.inference_mode()
def _predict(texts: list[str], model=None, device: str | None = None) -> list[dict]:
    model, device = model or MODEL, device or DEVICE
    enc = TOKENIZER(texts)
    out = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
    sp = out["sentiment_logits"].float().softmax(-1).cpu()
    ep = out["emotion_logits"].float().softmax(-1).cpu()
    n_tok = enc["attention_mask"].sum(1)
    return [{"sentiment": dict(zip(SENTIMENT_LABELS, sp[i].tolist())),
             "emotion": dict(zip(EMOTION_LABELS, ep[i].tolist())),
             "unknown_tokens": int(enc["dropped_tokens"][i]),
             "truncated": int(n_tok[i]) >= model.cfg.max_length} for i in range(len(texts))]


def _predict_sorted(texts: list[str], model=None, device: str | None = None) -> list[dict]:
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # less padding per batch
    out: list[dict | None] = [None] * len(texts)
    for s in range(0, len(order), 64):
        chunk = order[s : s + 64]
        for i, r in zip(chunk, _predict([texts[i] for i in chunk], model, device)):
            out[i] = r
    return out


# GPU time is reserved up front from each visitor's daily ZeroGPU quota, so keep the
# reservation small: real inference is ~3 s for 1,000 comments on the GPU.
@gpu(duration=30)
def _predict_gpu(texts: list[str]) -> list[dict]:
    return _predict_sorted(texts)


@gpu(duration=10)
def _predict_one_gpu(text: str) -> dict:
    return _predict([text])[0]


CPU_MODEL = None  # second copy of the model on CPU, loaded only if the GPU is unavailable


def _cpu_model():
    global CPU_MODEL
    if CPU_MODEL is None:
        t = time.perf_counter()
        CPU_MODEL = load_package(package_dir()).model.eval()
        print(f"CPU fallback model loaded in {time.perf_counter() - t:.1f}s", flush=True)
    return CPU_MODEL


def _gpu_unavailable(e: Exception) -> bool:
    m = str(e).lower()
    return ON_ZEROGPU and any(k in m for k in ("zerogpu", "quota", "gpu", "cuda", "no gpu"))


LAST_RUN_ON = {"device": DEVICE}


def predict_many(texts: list[str]) -> list[dict]:
    """GPU when available; same model on CPU when the visitor's GPU quota is used up."""
    try:
        res = _predict_gpu(texts)
        LAST_RUN_ON["device"] = DEVICE
        return res
    except Exception as e:  # noqa: BLE001
        if not _gpu_unavailable(e):
            raise
        print(f"GPU unavailable ({str(e)[:120]}); using CPU fallback", flush=True)
        LAST_RUN_ON["device"] = "cpu (GPU quota/busy fallback)"
        return _predict_sorted(texts, _cpu_model(), "cpu")


def predict_one(text: str) -> dict:
    try:
        return _predict_one_gpu(text)
    except Exception as e:  # noqa: BLE001
        if not _gpu_unavailable(e):
            raise
        return _predict([text], _cpu_model(), "cpu")[0]


# --------------------------------------------------------------- report flow
TABLE_COLS = ["text", "language", "sentiment", "confidence", "emotion", "confidence ", "topic"]
EMPTY_DASH = ('<div class="km-dash km-dash-empty"><div class="km-eyebrow">Your report</div>'
              '<p>Paste comments, upload a file or add a YouTube link above. The dashboard appears here.</p></div>')


def error_out(msg: str):
    return f'<div class="km-dash km-error"><b>Can’t analyse yet.</b> {html.escape(msg)}</div>', \
        pd.DataFrame(columns=TABLE_COLS), None, None


def run_report(c: "sources.Comments"):
    preds = predict_many(c.texts)
    langs = [detect_language(t) for t in c.texts]
    rep = insights.build(c.texts, preds, langs, c.dates, c.likes, TOKENIZER.tk, c.source, c.note)
    report_path = insights.standalone_report(rep["html"], CSS, c.source)
    return rep["html"], pd.DataFrame(rep["rows"], columns=TABLE_COLS), rep["csv"], report_path


def safely(make_comments):
    """Run a report; user-facing input problems and unexpected errors both become a
    readable message (full traceback goes to the Space logs)."""
    try:
        return run_report(make_comments())
    except sources.SourceError as e:
        return error_out(str(e))
    except Exception as e:  # noqa: BLE001 - shown to the user instead of a bare "Error"
        import traceback
        traceback.print_exc()
        msg = str(e)
        if "quota" in msg.lower() or "gpu" in msg.lower():
            return error_out(f"The free GPU is busy or today's GPU quota is used up ({msg[:160]}). "
                             "Please try again in a few minutes.")
        return error_out(f"Something went wrong while analysing ({type(e).__name__}: {msg[:160]}). "
                         "Please try again; if it keeps happening, send the link or file to the Space owner.")


def handle_paste(block: str):
    return safely(lambda: sources.from_paste(block, norm, MAX_ROWS))


def handle_file(path):
    return safely(lambda: sources.from_table(path, norm, MAX_ROWS))


def handle_youtube(url: str, order: str, limit: int):
    return safely(lambda: sources.from_youtube(url, norm, int(limit or 300),
                                               "time" if order == "Newest" else "relevance"))


# --------------------------------------------------------- single comment tab
def bars(probs: dict, colors: dict) -> str:
    return "".join(
        f'<div class="km-bar"><span class="km-bar-k">{k}</span><span class="km-track"><span class="km-fill" '
        f'style="width:{v * 100:.1f}%;background:{colors[k]}"></span></span><span class="km-bar-v">{v * 100:.0f}%</span></div>'
        for k, v in sorted(probs.items(), key=lambda kv: -kv[1]))


def analyze_one(text: str):
    t = norm(text)
    if not t:
        return '<p class="km-empty">Paste a comment to see its sentiment and emotion.</p>'
    try:
        r = predict_one(t)
    except Exception as e:  # noqa: BLE001
        return f'<p class="km-empty">Something went wrong ({html.escape(type(e).__name__)}). Please try again.</p>'
    lang = detect_language(t)
    s, sp = insights.top(r["sentiment"])
    e, ep = insights.top(r["emotion"])
    notes = []
    if lang in ("khmer", "mixed"):
        notes.append("Khmer accuracy is not measured yet: the classifier learned from English labels.")
    if r["unknown_tokens"]:
        notes.append(f"{r['unknown_tokens']} token(s) are outside the Khmer/English vocabulary; less reliable.")
    notes_html = "".join(f'<p class="km-note">{html.escape(n)}</p>' for n in notes)
    return f"""<div class="km-result"><span class="km-chip">{insights.LANG_NAMES[lang]}</span>
<div class="km-result-grid">
 <div class="km-panel"><div class="km-eyebrow">Sentiment</div><div class="km-big"><span class="km-dot" style="background:{insights.SENT_COLORS[s]}"></span>{s.capitalize()}<span class="km-pct">{sp * 100:.0f}%</span></div>{bars(r["sentiment"], insights.SENT_COLORS)}</div>
 <div class="km-panel"><div class="km-eyebrow">Emotion</div><div class="km-big"><span class="km-dot" style="background:{insights.EMO_COLORS[e]}"></span>{e.capitalize()}<span class="km-pct">{ep * 100:.0f}%</span></div>{bars(r["emotion"], insights.EMO_COLORS)}</div>
</div>{notes_html}<p class="km-fine">Probabilities are model estimates, not guarantees of correctness.</p></div>"""


# ---------------------------------------------------------------- page parts
SAMPLE = (HERE / "sample_comments.txt").read_text(encoding="utf-8")

NAV = """<nav class="km-nav"><a class="km-brand" href="#top"><span class="km-logo">ក</span>Khmer Comment <span class="km-brand-sub">Emotion</span></a>
<div class="km-links"><a href="#analyse">Analyse</a><a href="#method">How it works</a><a href="#evaluation">Accuracy</a></div></nav>"""

HERO = """<div class="km-hero" id="top">
  <div class="km-eyebrow">Customer feedback · Khmer · English</div>
  <h1>Turn customer comments into clear decisions.</h1>
  <p class="km-lead">Paste a YouTube link, a list of comments or a CSV/Excel export. It reads every comment in
    Khmer, English or both, then shows <b>how people feel</b>, <b>what they talk about</b> and <b>what to fix first</b>.</p>
  <p class="km-khmer">យល់ដឹងពីអារម្មណ៍អតិថិជន តាមរយៈមតិយោបល់របស់ពួកគេ</p>
  <div class="km-stats">
    <div><b>1,000</b><span>comments per report</span></div><div><b>7</b><span>emotions</span></div>
    <div><b>Auto</b><span>topic groups</span></div><div><b>No</b><span>sign-up</span></div></div>
  <p class="km-preview"><span class="km-chip">Preview</span> Classifier trained on English labels; Khmer accuracy not yet measured.</p>
</div>"""

METHOD = """<section class="km-section" id="method"><div class="km-section-head"><span class="km-eyebrow">How it works</span></div>
<div class="km-how">
 <div><b>1 · Collect</b><p>Pasted lines, a CSV/Excel column (dates and likes are picked up if present) or a YouTube video's public comments via the official YouTube Data API.</p></div>
 <div><b>2 · Classify</b><p>Each comment gets a sentiment (3 classes) and an emotion (7 classes) from one shared XLM-RoBERTa encoder with LoRA and two independent heads.</p></div>
 <div><b>3 · Group</b><p>Comments are grouped into topics by shared words: English words and Khmer subword pieces (Khmer has no spaces), TF-IDF + k-means. Topic names are the most distinctive words.</p></div>
 <div><b>4 · Prioritise</b><p>The topic with the most negative weight is flagged “Fix first”. Top complaints, praise and unanswered questions are listed; mood over time appears when dates exist.</p></div>
</div>
<p class="km-fine">No external AI APIs: the model runs inside this Space. Author names are never collected. Uploaded files are
processed for the report and not stored by the app.</p></section>"""

EVALUATION = """<section class="km-section" id="evaluation"><div class="km-section-head"><span class="km-eyebrow">Accuracy</span>
<span class="km-muted">English GoEmotions test split · 4,685 comments never used for training or model selection</span></div>
<div class="km-metrics">
 <div class="km-metric"><b>0.717</b><span>Sentiment accuracy</span></div><div class="km-metric"><b>0.696</b><span>Sentiment macro F1</span></div>
 <div class="km-metric"><b>0.781</b><span>Emotion accuracy</span></div><div class="km-metric"><b>0.623</b><span>Emotion macro F1</span></div></div>
<p class="km-fine"><b>Not yet measured:</b> Khmer and mixed-language accuracy; <code>stress</code> has no training examples yet.
Sentiment scores are against weak labels derived from GoEmotions emotions. Details on the
<a href="https://huggingface.co/sothearah/khmer-comment-emotion" target="_blank">model card</a>.</p></section>
<footer class="km-footer">Khmer Comment Emotion · by sothearah · <a href="https://huggingface.co/sothearah/khmer-comment-emotion" target="_blank">model</a></footer>"""

CSS = (HERE / "style.css").read_text(encoding="utf-8")
THEME = gr.themes.Base(primary_hue=gr.themes.colors.emerald, neutral_hue=gr.themes.colors.zinc,
                       font=[gr.themes.GoogleFont("Inter"), gr.themes.GoogleFont("Noto Sans Khmer"), "system-ui", "sans-serif"])
DARK_BY_DEFAULT = "() => { if (!document.body.classList.contains('dark')) document.body.classList.add('dark'); }"
TOGGLE_JS = "() => { document.body.classList.toggle('dark'); }"

with gr.Blocks(title="Khmer Comment Emotion · customer feedback in Khmer & English", fill_width=True) as demo:
    with gr.Row(elem_classes="km-navrow"):
        gr.HTML(NAV)
        theme_btn = gr.Button("Light / Dark", elem_classes="km-theme-btn", scale=0, size="sm")
    with gr.Row(elem_classes="km-top", equal_height=False):
        with gr.Column(scale=5, elem_classes="km-left"):
            gr.HTML(HERO)
        with gr.Column(scale=6, elem_classes="km-tool", elem_id="analyse"):
            with gr.Tabs():
                with gr.Tab("YouTube link"):
                    yt_url = gr.Textbox(show_label=False, placeholder="Paste a YouTube video link: https://www.youtube.com/watch?v=…")
                    with gr.Row():
                        yt_order = gr.Dropdown(["Top", "Newest"], value="Top", label="Comments", scale=1)
                        yt_limit = gr.Slider(100, MAX_ROWS, value=300, step=100, label="How many", scale=2)
                    go_yt = gr.Button("Build report", variant="primary", elem_classes="km-go")
                    gr.HTML('<p class="km-fine"><b>YouTube only.</b> Public top-level comments via the official YouTube Data API. For Facebook, TikTok or other platforms, use <b>Paste comments</b> or <b>CSV / Excel</b>. '
                            + ("" if YT_READY else "<b>Not configured yet on this Space.</b>") + "</p>")
                with gr.Tab("Paste comments"):
                    paste = gr.Textbox(show_label=False, lines=9,
                                       placeholder=f"One comment per line, up to {MAX_ROWS}. Khmer, English or mixed…")
                    with gr.Row():
                        go_paste = gr.Button("Build report", variant="primary", elem_classes="km-go")
                        sample_btn = gr.Button("Load sample comments", variant="secondary", scale=0)
                    gr.HTML('<p class="km-fine">The sample is a small set of restaurant comments written for this demo.</p>')
                with gr.Tab("CSV / Excel"):
                    upload = gr.File(label="CSV or Excel export: a 'text' or 'comment' column; optional 'date' and 'likes'",
                                     file_types=[".csv", ".xlsx", ".xls"], type="filepath")
                    go_file = gr.Button("Build report", variant="primary", elem_classes="km-go")
                with gr.Tab("Single comment"):
                    one = gr.Textbox(show_label=False, lines=4, placeholder="Paste one comment…")
                    go_one = gr.Button("Analyse", variant="primary", elem_classes="km-go")
                    one_out = gr.HTML('<p class="km-empty">Paste a comment to see its sentiment and emotion.</p>')
    dash = gr.HTML(EMPTY_DASH, elem_id="report")
    with gr.Row(elem_classes="km-downloads"):
        csv_file = gr.File(label="All comments (CSV)", interactive=False)
        report_file = gr.File(label="Shareable report (HTML)", interactive=False)
    with gr.Accordion("All analysed comments", open=False, elem_classes="km-acc"):
        table = gr.Dataframe(headers=TABLE_COLS, wrap=True, interactive=False)
    gr.HTML(METHOD)
    gr.HTML(EVALUATION)

    outputs = [dash, table, csv_file, report_file]
    theme_btn.click(None, None, None, js=TOGGLE_JS)
    sample_btn.click(lambda: SAMPLE, None, paste)
    go_paste.click(handle_paste, paste, outputs)
    go_file.click(handle_file, upload, outputs)
    go_yt.click(handle_youtube, [yt_url, yt_order, yt_limit], outputs)
    yt_url.submit(handle_youtube, [yt_url, yt_order, yt_limit], outputs)
    go_one.click(analyze_one, one, one_out)
    one.submit(analyze_one, one, one_out)

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, js=DARK_BY_DEFAULT, show_error=True)
