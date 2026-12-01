"""Khmer Comment Emotion: turn per-comment predictions into a dashboard + report.

Topic grouping is deliberately lexical (shared keywords), not based on the
classifier's embeddings: the encoder was fine-tuned for sentiment, so its
vectors tend to cluster by mood rather than by subject. Keywords are English
words plus Khmer subword pieces from the model's own SentencePiece tokenizer
(Khmer is written without spaces between words).
"""

from __future__ import annotations

import csv
import html
import math
import re
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

SENT = ["positive", "neutral", "negative"]
EMO = ["joy", "sadness", "anger", "fear", "surprise", "stress", "neutral"]
SENT_COLORS = {"positive": "#3fb68b", "neutral": "#9aa3ad", "negative": "#e5675f"}
EMO_COLORS = {"joy": "#f2c14e", "sadness": "#5b8def", "anger": "#e5675f", "fear": "#9b6cf0",
              "surprise": "#f2994a", "stress": "#e36fa8", "neutral": "#9aa3ad"}
LANG_NAMES = {"khmer": "Khmer", "english": "English", "mixed": "Mixed", "other": "Other"}

EN_STOP = set("""a about above after again all also am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further get got had has have having
he her here hers him his how i if in into is it its just like me more most my no nor not now of off on once only or
other our out over own same she should so some such than that the their them then there these they this those
through to too under until up very was we were what when where which while who whom why will with would you your
yours really much many one two also im ive dont didnt cant wont isnt its thats theres please thank thanks ok okay""".split())
# Common Khmer function words / particles (not topical).
KM_STOP = {"និង", "ជា", "នៅ", "បាន", "ណាស់", "ខ្ញុំ", "គឺ", "ដែល", "មាន", "នេះ", "នោះ", "ទេ", "ហើយ", "ក៏",
           "ពី", "ទៅ", "មក", "ដល់", "ឲ្យ", "អោយ", "ការ", "តែ", "ប៉ុន្តែ", "ដូច", "ថា", "នឹង", "របស់", "មិន", "អត់",
           "ពេក", "បន្តិច", "ច្រើន", "ទៀត", "ម្តង", "គេ", "យើង", "បង", "អូន", "ពួក", "ក្នុង", "លើ", "ជាមួយ", "សម្រាប់",
           "តើ", "ឬ", "ដោយ", "ទាំង", "អ្វី", "ណា", "ៗ", "។", "ចុះ", "ហ្នឹង", "នឹងមក", "សូម", "អរគុណ"}
KHMER_RE = re.compile(r"[ក-៿]+")
QUESTION_RE = re.compile(r"\?|？|តើ|ប៉ុន្មាន|ឬទេ|ទេ\s*$|អត់\s*$|ណា\s*$|how |when |where |what |why |do you|can i|is there",
                         re.IGNORECASE)
# Rhetorical "roll call" posts common under videos ("2026 anyone?", "who's still listening?")
# are not questions anyone needs to answer.
ROLLCALL_RE = re.compile(r"\b(anyone|anybody|any1)\b|who'?s?\s+(is\s+)?(still\s+)?(here|listening|watching)|"
                         r"\b(19|20)\d{2}\b\s*\?", re.IGNORECASE)


def is_question(text: str) -> bool:
    if ROLLCALL_RE.search(text) and len(text) < 120:
        return False
    return bool(QUESTION_RE.search(text))


KHMER_WORDLIKE = re.compile(r"[ក-ឳ][ក-៓]*")  # starts with a consonant/independent vowel


def _khmer_ok(p: str) -> bool:
    """Keep SentencePiece pieces that look like whole Khmer words: start with a full
    letter, don't end in a subscript marker (coeng, U+17D2), 3+ code points."""
    return (len(p) >= 3 and KHMER_WORDLIKE.fullmatch(p) is not None and not p.endswith("្")
            and p not in KM_STOP)


def keywords(text: str, tk) -> list[str]:
    """English words (3+ letters, no stop words) + word-like Khmer subword pieces."""
    out = [w for w in re.findall(r"[a-z][a-z']{2,}", text.lower()) if w.strip("'") not in EN_STOP]
    for run in KHMER_RE.findall(text):
        for piece in tk.encode(run, add_special_tokens=False).tokens:
            p = piece.replace("▁", "")
            if _khmer_ok(p):
                out.append(p)
    return out


def top(d: dict) -> tuple[str, float]:
    k = max(d, key=d.get)
    return k, d[k]


# -------------------------------------------------------------------- topics
def find_topics(texts: list[str], tk, preds: list[dict]) -> tuple[list[int], list[dict]]:
    """Returns (topic id per comment, -1 = no topic) and topic summaries."""
    n = len(texts)
    if n < 12:
        return [-1] * n, []
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer

    docs = [keywords(t, tk) for t in texts]
    try:
        vec = TfidfVectorizer(analyzer=lambda d: d, min_df=2, sublinear_tf=True)
        X = vec.fit_transform(docs)
    except ValueError:  # empty vocabulary
        return [-1] * n, []
    if X.shape[1] < 4:
        return [-1] * n, []
    has = np.asarray(X.sum(1)).ravel() > 0
    idx = np.where(has)[0]
    k = int(np.clip(round(math.sqrt(len(idx) / 3)), 2, 8))
    if len(idx) < k * 3:
        return [-1] * n, []
    km = KMeans(n_clusters=k, n_init=5, random_state=0).fit(X[idx])
    labels = np.full(n, -1)
    labels[idx] = km.labels_
    terms = np.array(vec.get_feature_names_out())
    overall = np.asarray(X[idx].mean(0)).ravel()

    topics, remap = [], {}
    for c in range(k):
        members = np.where(labels == c)[0]
        if len(members) < 3:
            labels[members] = -1
            continue
        lift = km.cluster_centers_[c] - overall
        name_terms = [terms[j] for j in np.argsort(-lift)[:6] if lift[j] > 0][:3]
        if not name_terms:
            labels[members] = -1
            continue
        sims = np.asarray(X[members] @ km.cluster_centers_[c]).ravel()
        rep = int(members[int(np.argmax(sims))])
        sc = Counter(top(preds[i]["sentiment"])[0] for i in members)
        ec = Counter(top(preds[i]["emotion"])[0] for i in members)
        size = len(members)
        neg = sc["negative"] / size
        remap[c] = len(topics)
        topics.append({"name": " · ".join(name_terms), "size": size, "negative": neg,
                       "positive": sc["positive"] / size, "emotion": ec.most_common(1)[0][0],
                       "example": texts[rep], "priority": neg * math.sqrt(size)})
    labels = [remap.get(int(l), -1) for l in labels]
    order = sorted(range(len(topics)), key=lambda i: -topics[i]["size"])
    new_id = {old: new for new, old in enumerate(order)}
    topics = [topics[i] for i in order]
    labels = [new_id.get(l, -1) for l in labels]
    if topics:
        worst = max(range(len(topics)), key=lambda i: topics[i]["priority"])
        if topics[worst]["negative"] >= 0.4:
            topics[worst]["fix_first"] = True
    return labels, topics


# ------------------------------------------------------------------ timeline
def timeline(dates: list[str | None], preds: list[dict]) -> list[dict]:
    pts = []
    for d, p in zip(dates, preds):
        if d:
            try:
                pts.append((datetime.fromisoformat(d.replace("Z", "+00:00")), top(p["sentiment"])[0]))
            except ValueError:
                pass
    if len(pts) < 5:
        return []
    span = (max(t for t, _ in pts) - min(t for t, _ in pts)).days
    weekly = span > 60
    buckets = defaultdict(Counter)
    for t, s in pts:
        key = t.strftime("%G-W%V") if weekly else t.strftime("%Y-%m-%d")
        buckets[key][s] += 1
    keys = sorted(buckets)[-30:]
    return [{"period": k, "count": sum(buckets[k].values()), "negative": buckets[k]["negative"] / sum(buckets[k].values())}
            for k in keys]


def timeline_svg(tl: list[dict]) -> str:
    if not tl:
        return ""
    w, h, pad = 760, 170, 26
    n, mx = len(tl), max(p["count"] for p in tl)
    bw = (w - 2 * pad) / n
    bars, line = [], []
    for i, p in enumerate(tl):
        x = pad + i * bw
        bh = (h - 2 * pad) * p["count"] / mx
        bars.append(f'<rect x="{x + bw * .15:.1f}" y="{h - pad - bh:.1f}" width="{bw * .7:.1f}" height="{bh:.1f}" '
                    f'rx="3" fill="var(--km-track)"><title>{p["period"]}: {p["count"]} comments</title></rect>')
        line.append(f"{x + bw / 2:.1f},{h - pad - (h - 2 * pad) * p['negative']:.1f}")
    labels = (f'<text x="{pad}" y="{h - 6}" class="km-ax">{tl[0]["period"]}</text>'
              f'<text x="{w - pad}" y="{h - 6}" text-anchor="end" class="km-ax">{tl[-1]["period"]}</text>')
    return (f'<svg viewBox="0 0 {w} {h}" class="km-svg" role="img" aria-label="Comments and negative share over time">'
            f'{"".join(bars)}<polyline points="{" ".join(line)}" fill="none" stroke="{SENT_COLORS["negative"]}" '
            f'stroke-width="2.5"/>{labels}</svg>'
            '<div class="km-legend"><span class="km-leg"><i style="background:var(--km-track)"></i>comments</span>'
            f'<span class="km-leg"><i style="background:{SENT_COLORS["negative"]}"></i>% negative</span></div>')


# ------------------------------------------------------------------ dashboard
def _esc(s: str, n: int = 220) -> str:
    s = s if len(s) <= n else s[: n - 1] + "…"
    return html.escape(s)


def _stack(counter: Counter, labels: list[str], colors: dict, n: int) -> str:
    seg = "".join(f'<span style="width:{counter[l] / n * 100:.2f}%;background:{colors[l]}" title="{l}: {counter[l]}"></span>'
                  for l in labels if counter[l])
    legend = "".join(f'<span class="km-leg"><i style="background:{colors[l]}"></i>{l} {counter[l] / n * 100:.0f}%</span>'
                     for l in labels if counter[l])
    return f'<div class="km-stack">{seg}</div><div class="km-legend">{legend}</div>'


def _comment_list(items: list[tuple[str, float, int | None]], color: str, empty: str) -> str:
    if not items:
        return f'<p class="km-empty">{empty}</p>'
    lis = "".join(f'<li><span class="km-dot" style="background:{color}"></span>{_esc(t)}'
                  f'<span class="km-meta">{p * 100:.0f}%{f" · {lk} likes" if lk else ""}</span></li>'
                  for t, p, lk in items)
    return f'<ul class="km-list">{lis}</ul>'


def build(texts, preds, langs, dates, likes, tk, source: str, note: str) -> dict:
    n = len(texts)
    sc = Counter(top(p["sentiment"])[0] for p in preds)
    ec = Counter(top(p["emotion"])[0] for p in preds)
    lc = Counter(langs)
    labels, topics = find_topics(texts, tk, preds)
    tl = timeline(dates, preds)

    def ranked(label: str, k: int = 5):
        idx = [i for i, p in enumerate(preds) if top(p["sentiment"])[0] == label]
        idx.sort(key=lambda i: (-(likes[i] or 0) if any(likes) else 0, -preds[i]["sentiment"][label]))
        return [(texts[i], preds[i]["sentiment"][label], likes[i]) for i in idx[:k]]

    q_idx = [i for i, t in enumerate(texts) if is_question(t) and top(preds[i]["sentiment"])[0] != "positive"]
    questions = [(texts[i], preds[i]["sentiment"][top(preds[i]["sentiment"])[0]], likes[i]) for i in q_idx[:6]]
    top_emo = next((e for e, _ in ec.most_common() if e != "neutral"), "neutral")

    topic_html = ""
    if topics:
        rows = []
        for t in topics:
            flag = '<span class="km-flag">Fix first</span>' if t.get("fix_first") else ""
            rows.append(f"""
<div class="km-topic">
  <div class="km-topic-head"><b>{html.escape(t["name"])}</b>{flag}<span class="km-meta">{t["size"]} comments</span></div>
  <div class="km-topic-bar"><span class="km-track"><span class="km-fill" style="width:{t["negative"] * 100:.1f}%;background:{SENT_COLORS["negative"]}"></span></span>
    <span class="km-meta">{t["negative"] * 100:.0f}% negative · mostly {t["emotion"]}</span></div>
  <p class="km-quote">“{_esc(t["example"], 160)}”</p>
</div>""")
        topic_html = f"""
<div class="km-block km-wide"><div class="km-block-title">Topics <span class="km-meta">grouped by shared words · approximate</span></div>
  <div class="km-topics">{''.join(rows)}</div></div>"""
    elif n >= 1:
        topic_html = ('<div class="km-block km-wide"><div class="km-block-title">Topics</div>'
                      '<p class="km-empty">Topics appear when there are at least 12 comments with shared words.</p></div>')

    time_html = (f'<div class="km-block km-wide"><div class="km-block-title">Mood over time</div>{timeline_svg(tl)}</div>'
                 if tl else "")
    langs_txt = " · ".join(f"{LANG_NAMES[l]} {lc[l]}" for l in ("khmer", "english", "mixed", "other") if lc[l])
    khmer_share = (lc["khmer"] + lc["mixed"]) / n

    dashboard = f"""
<div class="km-dash">
  <div class="km-dash-head"><div><div class="km-eyebrow">Insights report</div><h2>{html.escape(source)}</h2></div>
    <p class="km-fine">{html.escape(note)}</p></div>
  <div class="km-kpis">
    <div class="km-kpi"><b>{n}</b><span>comments</span></div>
    <div class="km-kpi"><b style="color:{SENT_COLORS['positive']}">{sc['positive'] / n * 100:.0f}%</b><span>positive</span></div>
    <div class="km-kpi"><b style="color:{SENT_COLORS['negative']}">{sc['negative'] / n * 100:.0f}%</b><span>negative</span></div>
    <div class="km-kpi"><b>{top_emo}</b><span>main emotion (excl. neutral)</span></div>
    <div class="km-kpi"><b>{len(questions)}</b><span>questions to answer</span></div>
  </div>
  <div class="km-grid2">
    <div class="km-block"><div class="km-block-title">Sentiment</div>{_stack(sc, SENT, SENT_COLORS, n)}</div>
    <div class="km-block"><div class="km-block-title">Emotion</div>{_stack(ec, EMO, EMO_COLORS, n)}</div>
  </div>
  {topic_html}
  <div class="km-grid3">
    <div class="km-block"><div class="km-block-title">Most negative <span class="km-meta">check by hand</span></div>{_comment_list(ranked("negative"), SENT_COLORS["negative"], "No negative comments.")}</div>
    <div class="km-block"><div class="km-block-title">Top praise</div>{_comment_list(ranked("positive"), SENT_COLORS["positive"], "No positive comments.")}</div>
    <div class="km-block"><div class="km-block-title">Questions to answer</div>{_comment_list(questions, "#5b8def", "No open questions found.")}</div>
  </div>
  {time_html}
  <p class="km-fine">Languages: {langs_txt}.{" Khmer/mixed text is " + f"{khmer_share * 100:.0f}" + "% of this data; Khmer accuracy is not measured yet." if khmer_share else ""}
    Labels are model estimates and can be wrong.</p>
  <p class="km-fine"><b>Built for customer feedback.</b> On fan or entertainment content (music, films, games), "negative"
    often means emotional or nostalgic rather than unhappy, and jokes or sarcasm can be misread. Read the
    "Most negative" comments yourself before acting on them.</p>
</div>"""

    # Table rows + CSV + standalone HTML report
    rows, csv_path = [], Path(tempfile.mkdtemp()) / "khmer_comment_emotion.csv"
    topic_name = {i: t["name"] for i, t in enumerate(topics)}
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["text", "language", "sentiment", "sentiment_confidence", "emotion", "emotion_confidence", "topic",
                    "likes", "date", *[f"p_{l}" for l in SENT], *[f"p_{l}" for l in EMO]])
        for i, (t, p) in enumerate(zip(texts, preds)):
            s, sp = top(p["sentiment"])
            e, ep = top(p["emotion"])
            tp = topic_name.get(labels[i], "")
            rows.append([t, LANG_NAMES[langs[i]], s, round(sp, 3), e, round(ep, 3), tp])
            w.writerow([t, LANG_NAMES[langs[i]], s, round(sp, 4), e, round(ep, 4), tp, likes[i] if likes[i] is not None else "",
                        dates[i] or "", *[round(p["sentiment"][l], 4) for l in SENT],
                        *[round(p["emotion"][l], 4) for l in EMO]])
    return {"html": dashboard, "rows": rows, "csv": str(csv_path), "topics": topics}


def standalone_report(dashboard_html: str, css: str, title: str) -> str:
    path = Path(tempfile.mkdtemp()) / "khmer_comment_emotion_report.html"
    path.write_text(f"""<!doctype html><html lang="en" class="dark"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(title)} · Khmer Comment Emotion</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Noto+Sans+Khmer:wght@400;600&display=swap" rel="stylesheet">
<style>{css}
body {{ font-family: Inter, "Noto Sans Khmer", system-ui, sans-serif; max-width: 1100px; margin: 32px auto; padding: 0 20px; }}
</style></head><body class="dark">{dashboard_html}
<p class="km-fine">Generated by Khmer Comment Emotion · https://huggingface.co/spaces/sothearah/khmer-comment-emotion</p></body></html>""",
                    encoding="utf-8")
    return str(path)
