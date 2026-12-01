"""Phase 3 baselines, evaluated on the VALIDATION split (test is reserved).

Run:  .venv\\Scripts\\python.exe -I training\\src\\baseline.py [--config training/configs/baseline.yaml]

Baselines
  1. majority       - predict each task's most frequent training class (no model)
  2. untrained_heads - pretrained XLM-R encoder + randomly initialised heads
                       (the spec's "before fine-tuning" baseline; expected ~chance)
  3. probe_<w>      - frozen pretrained encoder + heads trained on cached pooled
                       features, for each class-weighting variant <w>

Model selection for the probe (epoch and variant): highest validation
mean(sentiment macro F1, emotion macro F1). Because the same validation split
is used for selection and reporting here, these numbers are optimistic;
Phase 5 reports the final comparison on the untouched test split.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_loader import IGNORE_INDEX, label_ids, length_sorted_batches, load_split  # noqa: E402
from label_mapping import EMOTION2ID, EMOTION_LABELS, SENTIMENT2ID, SENTIMENT_LABELS  # noqa: E402
from metrics import evaluate_frame, headline  # noqa: E402
from model import ClassificationHead, MultiTaskConfig, MultiTaskModel, count_parameters  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
PROC = psutil.Process()


def peak_ram_mb() -> float:
    mi = PROC.memory_info()
    return round(getattr(mi, "peak_wset", mi.rss) / 2**20, 1)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------- features
def encode_texts(model: MultiTaskModel, tokenizer, texts: list[str], max_length: int, bs: int) -> np.ndarray:
    out = np.zeros((len(texts), model.encoder.config.hidden_size), dtype=np.float32)
    batches = length_sorted_batches(texts, bs)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for b, idx in enumerate(batches, 1):
            enc = tokenizer([texts[i] for i in idx], padding="longest", truncation=True,
                            max_length=max_length, return_tensors="pt")
            out[idx] = model.encode(enc["input_ids"], enc["attention_mask"]).numpy()
            if b % 100 == 0 or b == len(batches):
                el = time.perf_counter() - t0
                log(f"  encoded {min(b * bs, len(texts))}/{len(texts)}  ({b * bs / el:.0f} texts/s)")
    return out


def cached_features(name: str, df: pd.DataFrame, model, tokenizer, cfg: dict) -> tuple[np.ndarray, dict]:
    m = cfg["model"]
    digest = hashlib.sha256(("\n".join(df["uid"] + "\t" + df["text"])).encode("utf-8")).hexdigest()[:12]
    path = ROOT / cfg["output"]["cache_dir"] / (
        f"{name}_{m['base_revision'][:8]}_{m['pooling']}_len{m['max_length']}_{digest}.npy")
    if path.exists():
        log(f"{name}: using cached features {path.name}")
        return np.load(path), {"cached": True}
    log(f"{name}: encoding {len(df)} texts ...")
    t0 = time.perf_counter()
    feats = encode_texts(model, tokenizer, df["text"].tolist(), m["max_length"], cfg["runtime"]["inference_batch_size"])
    secs = time.perf_counter() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, feats)
    return feats, {"cached": False, "seconds": round(secs, 1), "texts_per_second": round(len(df) / secs, 1)}


# -------------------------------------------------------------------- heads
def predict(model: MultiTaskModel, feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        s, e = model.heads(torch.from_numpy(feats))
    return s.softmax(-1).numpy(), e.softmax(-1).numpy()


def reset_heads(model: MultiTaskModel, seed: int) -> None:
    torch.manual_seed(seed)
    c, h = model.cfg, model.encoder.config.hidden_size
    model.sentiment_head = ClassificationHead(h, len(c.sentiment_labels), c.head_type, c.head_dropout)
    model.emotion_head = ClassificationHead(h, len(c.emotion_labels), c.head_type, c.head_dropout)


def class_weights(ids: np.ndarray, n: int, mode: str) -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = np.bincount(ids[ids != IGNORE_INDEX], minlength=n).astype(np.float64)
    if mode != "inverse_sqrt":
        raise ValueError(mode)
    w = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1)), 0.0)
    w = w / ((counts * w).sum() / counts.sum())  # labelled-sample-weighted mean weight = 1
    return torch.tensor(w, dtype=torch.float32)


def selection_score(m: dict) -> float:
    o = m["overall"]
    return (o["sentiment"]["macro_f1"] + o["emotion"]["macro_f1"]) / 2


def train_probe(model, X_tr, s_tr, e_tr, X_va, df_va, s_va, e_va, pcfg: dict, weighting: str, seed: int) -> dict:
    reset_heads(model, seed)
    model.set_class_weights(class_weights(s_tr, len(SENTIMENT_LABELS), weighting),
                            class_weights(e_tr, len(EMOTION_LABELS), weighting))
    params = list(model.sentiment_head.parameters()) + list(model.emotion_head.parameters())
    opt = torch.optim.AdamW(params, lr=pcfg["lr"], weight_decay=pcfg["weight_decay"])
    Xt, St, Et = torch.from_numpy(X_tr), torch.from_numpy(s_tr), torch.from_numpy(e_tr)
    rng = np.random.default_rng(seed)
    best, history = None, []
    for epoch in range(1, pcfg["epochs"] + 1):
        model.train()
        order = rng.permutation(len(X_tr))
        tot, ls_sum, le_sum, nb = 0.0, 0.0, 0.0, 0
        for i in range(0, len(order), pcfg["batch_size"]):
            idx = order[i : i + pcfg["batch_size"]]
            s_log, e_log = model.heads(Xt[idx])
            out = model.compute_loss(s_log, e_log, St[idx], Et[idx])
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            opt.step()
            tot += out["loss"].item(); ls_sum += out["sentiment_loss"].item(); le_sum += out["emotion_loss"].item(); nb += 1
        sp, ep = predict(model, X_va)
        m = evaluate_frame(df_va, s_va, sp.argmax(1), e_va, ep.argmax(1), SENTIMENT_LABELS, EMOTION_LABELS)
        score = selection_score(m)
        history.append({"epoch": epoch, "train_loss": tot / nb, "train_sentiment_loss": ls_sum / nb,
                        "train_emotion_loss": le_sum / nb, "val_sentiment_macro_f1": m["overall"]["sentiment"]["macro_f1"],
                        "val_emotion_macro_f1": m["overall"]["emotion"]["macro_f1"], "val_selection_score": score})
        log(f"  [{weighting}] epoch {epoch:2d} loss={tot / nb:.4f} (s={ls_sum / nb:.4f} e={le_sum / nb:.4f}) "
            f"val sentF1={m['overall']['sentiment']['macro_f1']:.4f} emoF1={m['overall']['emotion']['macro_f1']:.4f}")
        if best is None or score > best["score"]:
            best = {"score": score, "epoch": epoch, "metrics": m,
                    "state": {"s": copy.deepcopy(model.sentiment_head.state_dict()),
                              "e": copy.deepcopy(model.emotion_head.state_dict())}}
    model.sentiment_head.load_state_dict(best["state"]["s"])
    model.emotion_head.load_state_dict(best["state"]["e"])
    model.set_class_weights(None, None)
    return {"best_epoch": best["epoch"], "best_score": best["score"], "metrics": best["metrics"], "history": history}


# ------------------------------------------------------------------ reports
def write_reports(report_dir: Path, results: dict, run_info: dict) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metrics.json").write_text(json.dumps({"run_info": run_info, "results": results}, indent=2), encoding="utf-8")
    rows = [{"model": name, **headline(r["metrics"])} for name, r in results.items()]
    pd.DataFrame(rows).to_csv(report_dir / "summary.csv", index=False)
    cm_dir = report_dir / "confusion_matrices"
    cm_dir.mkdir(exist_ok=True)
    for name, r in results.items():
        for task in ("sentiment", "emotion"):
            cm = r["metrics"]["overall"][task]["confusion_matrix"]
            pd.DataFrame(cm["rows_true_cols_pred"], index=[f"true_{l}" for l in cm["labels"]],
                         columns=[f"pred_{l}" for l in cm["labels"]]).to_csv(cm_dir / f"{name}_{task}.csv")
    (report_dir / "README.md").write_text(render_md(results, run_info), encoding="utf-8")


def fmt(x) -> str:
    return "n/a" if x is None else f"{x:.4f}"


def render_md(results: dict, info: dict) -> str:
    L = ["# Phase 3 baseline report (validation split)", "",
         "Generated by `training/src/baseline.py`. **Validation split only**; the test split is untouched. "
         "Probe epoch/variant were selected on this same split, so probe numbers are optimistic.", "",
         "| Model | Sentiment acc | Sentiment macro F1 | Emotion acc | Emotion macro F1 |",
         "|---|---:|---:|---:|---:|"]
    for name, r in results.items():
        h = headline(r["metrics"])
        L.append(f"| {name} | {fmt(h['sentiment_accuracy'])} | {fmt(h['sentiment_macro_f1'])} | "
                 f"{fmt(h['emotion_accuracy'])} | {fmt(h['emotion_macro_f1'])} |")
    any_m = next(iter(results.values()))["metrics"]
    L += ["", "## Coverage caveats", "",
          f"- Emotion macro F1 is averaged over: {any_m['overall']['emotion']['macro_over_classes']} "
          f"(no validation support: {any_m['overall']['emotion']['classes_without_support']}).",
          "- Validation rows by language: " + ", ".join(
              f"{k}={v['rows']}" for k, v in any_m["by_language"].items()) + ". Khmer/mixed metrics: **not measurable yet**.",
          "- Sentiment labels in this split are rule-derived (`weak_from_goemotions_emotion`), not human sentiment judgments.",
          "", "## Per-class F1 (emotion)", "",
          "| Model | " + " | ".join(EMOTION_LABELS) + " |", "|---|" + "---:|" * len(EMOTION_LABELS)]
    for name, r in results.items():
        pc = r["metrics"]["overall"]["emotion"]["per_class"]
        L.append(f"| {name} | " + " | ".join(
            fmt(pc[l]["f1"]) if pc[l]["support"] else "no support" for l in EMOTION_LABELS) + " |")
    L += ["", "## Per-class F1 (sentiment)", "", "| Model | " + " | ".join(SENTIMENT_LABELS) + " |",
          "|---|" + "---:|" * len(SENTIMENT_LABELS)]
    for name, r in results.items():
        pc = r["metrics"]["overall"]["sentiment"]["per_class"]
        L.append(f"| {name} | " + " | ".join(fmt(pc[l]["f1"]) for l in SENTIMENT_LABELS) + " |")
    L += ["", "## Run info", "", "```json", json.dumps(info, indent=2), "```", ""]
    return "\n".join(L)


# --------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "training/configs/baseline.yaml"))
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text(encoding="utf-8"))
    seed = cfg["runtime"]["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    if cfg["runtime"]["num_threads"]:
        torch.set_num_threads(cfg["runtime"]["num_threads"])
    t_start = time.perf_counter()

    from transformers import AutoTokenizer

    m = cfg["model"]
    mcfg = MultiTaskConfig(
        base_model=m["base_model"], base_revision=m["base_revision"], pooling=m["pooling"],
        head_type=m["head_type"], head_dropout=m["head_dropout"], max_length=m["max_length"],
        sentiment_weight=cfg["loss"]["sentiment_weight"], emotion_weight=cfg["loss"]["emotion_weight"])
    tokenizer = AutoTokenizer.from_pretrained(m["base_model"], revision=m["base_revision"], local_files_only=True)
    model = MultiTaskModel.from_pretrained(mcfg).eval()
    model.freeze_encoder()

    # Shape / label-mapping check on real text through the real model.
    probe_texts = ["ខ្ញុំសប្បាយចិត្តណាស់", "I am very disappointed", "ថ្ងៃនេះ so amazing"]
    enc = tokenizer(probe_texts, padding="longest", return_tensors="pt")
    with torch.no_grad():
        pooled = model.encode(enc["input_ids"], enc["attention_mask"])
        s_log, e_log = model.heads(pooled)
    shapes = {"input_ids": list(enc["input_ids"].shape), "pooled": list(pooled.shape),
              "sentiment_logits": list(s_log.shape), "emotion_logits": list(e_log.shape)}
    assert shapes["pooled"] == [3, 768] and shapes["sentiment_logits"] == [3, 3] and shapes["emotion_logits"] == [3, 7]
    log(f"shape check OK: {shapes}")

    df_tr, df_va = load_split(ROOT / cfg["data"]["train"]), load_split(ROOT / cfg["data"]["validation"])
    s_tr, e_tr = label_ids(df_tr["sentiment"], SENTIMENT2ID), label_ids(df_tr["emotion"], EMOTION2ID)
    s_va, e_va = label_ids(df_va["sentiment"], SENTIMENT2ID), label_ids(df_va["emotion"], EMOTION2ID)
    log(f"train={len(df_tr)} validation={len(df_va)}")

    results: dict = {}

    # 1. majority class
    maj_s = int(np.bincount(s_tr[s_tr != IGNORE_INDEX]).argmax())
    maj_e = int(np.bincount(e_tr[e_tr != IGNORE_INDEX]).argmax())
    results["majority"] = {
        "predicts": {"sentiment": SENTIMENT_LABELS[maj_s], "emotion": EMOTION_LABELS[maj_e]},
        "metrics": evaluate_frame(df_va, s_va, np.full(len(df_va), maj_s), e_va, np.full(len(df_va), maj_e),
                                  SENTIMENT_LABELS, EMOTION_LABELS)}

    # Encoder features (frozen pretrained encoder, eval mode).
    X_tr, enc_tr = cached_features("train", df_tr, model, tokenizer, cfg)
    X_va, enc_va = cached_features("validation", df_va, model, tokenizer, cfg)

    # 2. untrained heads
    reset_heads(model, seed)
    sp, ep = predict(model, X_va)
    results["untrained_heads"] = {"metrics": evaluate_frame(df_va, s_va, sp.argmax(1), e_va, ep.argmax(1),
                                                            SENTIMENT_LABELS, EMOTION_LABELS)}

    # 3. frozen-encoder probes
    best_name, best_state = None, None
    for w in cfg["probe"]["class_weighting"]:
        log(f"training probe heads, class_weighting={w}")
        r = train_probe(model, X_tr, s_tr, e_tr, X_va, df_va, s_va, e_va, cfg["probe"], w, seed)
        results[f"probe_{w}"] = r
        if best_name is None or r["best_score"] > results[best_name]["best_score"]:
            best_name = f"probe_{w}"
            best_state = (copy.deepcopy(model.sentiment_head.state_dict()), copy.deepcopy(model.emotion_head.state_dict()))

    # Save best probe heads, then verify reload + end-to-end path.
    model.sentiment_head.load_state_dict(best_state[0])
    model.emotion_head.load_state_dict(best_state[1])
    model.eval()
    out_dir = ROOT / cfg["output"]["model_dir"]
    model.save_heads(out_dir, {"variant": best_name, "selection": "val mean(sentiment,emotion) macro F1"})
    params = count_parameters(model)

    reloaded = MultiTaskModel(model.encoder, MultiTaskConfig.from_json(out_dir / "khmersense_config.json")).eval()
    reloaded.load_heads(out_dir)
    sub = df_va.head(32)
    enc = tokenizer(sub["text"].tolist(), padding="longest", truncation=True, max_length=m["max_length"], return_tensors="pt")
    with torch.no_grad():
        e2e = reloaded(enc["input_ids"], enc["attention_mask"])
    sp_c, ep_c = predict(model, X_va[:32])
    diff = max(float(np.abs(e2e["sentiment_logits"].softmax(-1).numpy() - sp_c).max()),
               float(np.abs(e2e["emotion_logits"].softmax(-1).numpy() - ep_c).max()))
    reload_ok = diff < 1e-4
    log(f"reload + end-to-end check: max prob diff={diff:.2e} -> {'OK' if reload_ok else 'FAILED'}")
    assert reload_ok, "reloaded heads / end-to-end path do not reproduce cached-path predictions"

    import transformers
    run_info = {
        "python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
        "threads": torch.get_num_threads(), "on_ac_power": getattr(psutil.sensors_battery(), "power_plugged", None),
        "model_config": mcfg.__dict__, "probe_config": cfg["probe"], "seed": seed,
        "shape_check": shapes, "parameters_frozen_probe": params,
        "encoding": {"train": enc_tr, "validation": enc_va},
        "best_probe": best_name, "saved_heads": str(out_dir.relative_to(ROOT)).replace("\\", "/"),
        "reload_check_max_prob_diff": diff, "peak_ram_mb": peak_ram_mb(),
        "total_seconds": round(time.perf_counter() - t_start, 1),
    }
    write_reports(ROOT / cfg["output"]["report_dir"], results, run_info)
    log("summary:")
    for name, r in results.items():
        h = headline(r["metrics"])
        log(f"  {name:18s} sent acc={fmt(h['sentiment_accuracy'])} F1={fmt(h['sentiment_macro_f1'])} | "
            f"emo acc={fmt(h['emotion_accuracy'])} F1={fmt(h['emotion_macro_f1'])}")
    log(f"params: {params}; peak RAM {run_info['peak_ram_mb']} MB; total {run_info['total_seconds']} s")


if __name__ == "__main__":
    main()
