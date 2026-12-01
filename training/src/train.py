"""Phase 4: LoRA fine-tuning of the multi-task XLM-R classifier.

Run:
  .venv\\Scripts\\python.exe -I training\\src\\train.py --smoke                 # 200-example pipeline test
  .venv\\Scripts\\python.exe -I training\\src\\train.py --train-size 2000 --run-name lora_2k
Options override the YAML config (training/configs/lora_config.yaml).

Per run, writes:
  training/outputs/lora_runs/<run>/best/        adapter + both heads + config (best epoch only)
  training/outputs/lora_runs/<run>/history.jsonl
  evaluation/reports/phase4_lora/<run>/{report.json, README.md}

Best checkpoint = highest VALIDATION mean(sentiment macro F1, emotion macro F1),
evaluated after every epoch. The test split is never read.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_loader import (  # noqa: E402
    IGNORE_INDEX, Collator, MultiTaskDataset, label_ids, length_sorted_batches, load_split, sample_train,
)
from label_mapping import EMOTION2ID, EMOTION_LABELS, SENTIMENT2ID, SENTIMENT_LABELS  # noqa: E402
from lora import apply_lora, load_checkpoint, restore_trainable_state, save_checkpoint, trainable_state  # noqa: E402
from metrics import evaluate_frame, headline  # noqa: E402
from model import MultiTaskConfig, MultiTaskModel  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
PROC = psutil.Process()


def mem() -> dict:
    mi = PROC.memory_info()
    return {"rss_mb": round(mi.rss / 2**20), "peak_mb": round(getattr(mi, "peak_wset", mi.rss) / 2**20),
            "sys_avail_mb": round(psutil.virtual_memory().available / 2**20)}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def keep_system_awake() -> bool:
    """Ask Windows not to idle-sleep while this process runs (released
    automatically at exit). Does not override closing the laptop lid."""
    if sys.platform != "win32":
        return False
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    return bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))


def class_weights(ids: np.ndarray, n: int, mode: str) -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = np.bincount(ids[ids != IGNORE_INDEX], minlength=n).astype(np.float64)
    w = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1)), 0.0)
    return torch.tensor(w / ((counts * w).sum() / counts.sum()), dtype=torch.float32)


@torch.no_grad()
def predict(model: MultiTaskModel, tokenizer, texts: list[str], max_length: int, bs: int) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    s = np.zeros((len(texts), len(SENTIMENT_LABELS)), dtype=np.float32)
    e = np.zeros((len(texts), len(EMOTION_LABELS)), dtype=np.float32)
    for idx in length_sorted_batches(texts, bs):
        enc = tokenizer([texts[i] for i in idx], padding="longest", truncation=True, max_length=max_length, return_tensors="pt")
        out = model(enc["input_ids"], enc["attention_mask"])
        s[idx] = out["sentiment_logits"].numpy()
        e[idx] = out["emotion_logits"].numpy()
    return s, e  # logits


def masked_mean_ce(logits: np.ndarray, labels: np.ndarray) -> float | None:
    keep = labels != IGNORE_INDEX
    if not keep.any():
        return None
    return float(F.cross_entropy(torch.from_numpy(logits[keep]), torch.from_numpy(labels[keep])))


def evaluate(model, tokenizer, df, s_ids, e_ids, cfg) -> dict:
    t0 = time.perf_counter()
    s_log, e_log = predict(model, tokenizer, df["text"].tolist(), cfg["model"]["max_length"], cfg["training"]["eval_batch_size"])
    m = evaluate_frame(df, s_ids, s_log.argmax(1), e_ids, e_log.argmax(1), SENTIMENT_LABELS, EMOTION_LABELS)
    return {"metrics": m, "sentiment_loss": masked_mean_ce(s_log, s_ids), "emotion_loss": masked_mean_ce(e_log, e_ids),
            "score": (m["overall"]["sentiment"]["macro_f1"] + m["overall"]["emotion"]["macro_f1"]) / 2,
            "seconds": round(time.perf_counter() - t0, 1)}


def build_cfg(args) -> dict:
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.smoke:
        s = cfg["smoke"]
        cfg["data"].update(train_size=s["train_size"], val_size=s["val_size"])
        cfg["training"].update(epochs=s["epochs"], batch_size=s["batch_size"], grad_accum=s["grad_accum"])
    if args.train_size is not None:
        cfg["data"]["train_size"] = None if args.train_size <= 0 else args.train_size
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.sampling is not None:
        cfg["data"]["sampling"] = args.sampling
    if args.class_weighting is not None:
        cfg["loss"]["class_weighting"] = args.class_weighting
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "training/configs/lora_config.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--train-size", type=int, help="<=0 means all rows")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--sampling", choices=["balanced_emotion", "balanced_emotion_natural_sentiment", "stratified"])
    ap.add_argument("--class-weighting", choices=["none", "inverse_sqrt"])
    ap.add_argument("--run-name")
    args = ap.parse_args()
    cfg = build_cfg(args)
    tc, dc = cfg["training"], cfg["data"]
    run = args.run_name or ("smoke" if args.smoke else f"lora_{dc['train_size'] or 'all'}_{time.strftime('%Y%m%d_%H%M')}")
    run_dir, report_dir = ROOT / cfg["output"]["runs_dir"] / run, ROOT / cfg["output"]["report_dir"] / run
    run_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    torch.manual_seed(tc["seed"])
    np.random.seed(tc["seed"])
    if tc["num_threads"]:
        torch.set_num_threads(tc["num_threads"])
    t_start = time.perf_counter()
    awake = keep_system_awake()
    battery = psutil.sensors_battery()
    log(f"run={run} smoke={args.smoke} threads={torch.get_num_threads()} keep_awake={awake} "
        f"on_ac_power={getattr(battery, 'power_plugged', None)} mem={mem()}")
    if battery is not None and not battery.power_plugged:
        log("WARNING: running on battery - training will be slower and speed numbers are not representative")

    # ------------------------------------------------------------------ data
    df_tr = sample_train(load_split(ROOT / dc["train"]), dc["train_size"], dc["sampling"], tc["seed"])
    df_va = load_split(ROOT / dc["validation"])
    if dc["val_size"]:
        df_va = sample_train(df_va, dc["val_size"], "stratified", tc["seed"])
    s_tr, e_tr = label_ids(df_tr["sentiment"], SENTIMENT2ID), label_ids(df_tr["emotion"], EMOTION2ID)
    s_va, e_va = label_ids(df_va["sentiment"], SENTIMENT2ID), label_ids(df_va["emotion"], EMOTION2ID)
    data_info = {"train_rows": len(df_tr), "validation_rows": len(df_va),
                 "train_emotion": df_tr["emotion"].fillna("<none>").value_counts().to_dict(),
                 "train_sentiment": df_tr["sentiment"].fillna("<none>").value_counts().to_dict(),
                 "train_language": df_tr["language"].value_counts().to_dict()}
    log(f"data: {data_info}")

    # ----------------------------------------------------------------- model
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    m = cfg["model"]
    mcfg = MultiTaskConfig(base_model=m["base_model"], base_revision=m["base_revision"], pooling=m["pooling"],
                           head_type=m["head_type"], head_dropout=m["head_dropout"], max_length=m["max_length"],
                           sentiment_weight=cfg["loss"]["sentiment_weight"], emotion_weight=cfg["loss"]["emotion_weight"])
    tokenizer = AutoTokenizer.from_pretrained(m["base_model"], revision=m["base_revision"], local_files_only=True)
    model = MultiTaskModel.from_pretrained(mcfg)
    lc = cfg["lora"]
    params_report = apply_lora(model, lc["r"], lc["alpha"], lc["dropout"], lc["target_modules"], lc["bias"])
    log(f"trainable parameters: {params_report['trainable']:,} / {params_report['total']:,} "
        f"({params_report['trainable_pct']}%) by group {params_report['trainable_by_group']}; "
        f"LoRA-wrapped modules={params_report['lora_wrapped_modules']}; base frozen={params_report['encoder_base_frozen']}")
    if tc["gradient_checkpointing"]:
        model.encoder.base_model.model.activation_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        model.encoder.enable_input_require_grads()
    model.set_class_weights(class_weights(s_tr, len(SENTIMENT_LABELS), cfg["loss"]["class_weighting"]),
                            class_weights(e_tr, len(EMOTION_LABELS), cfg["loss"]["class_weighting"]))
    log(f"model ready, mem={mem()}")

    gen = torch.Generator().manual_seed(tc["seed"])
    loader = torch.utils.data.DataLoader(MultiTaskDataset(df_tr), batch_size=tc["batch_size"], shuffle=True,
                                         collate_fn=Collator(tokenizer, m["max_length"]), generator=gen)
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    opt = torch.optim.AdamW([{"params": lora_params, "lr": tc["lr"]}, {"params": head_params, "lr": tc["head_lr"]}],
                            weight_decay=tc["weight_decay"])
    steps_per_epoch = math.ceil(len(loader) / tc["grad_accum"])
    total_steps = steps_per_epoch * tc["epochs"]
    sched = get_linear_schedule_with_warmup(opt, int(tc["warmup_ratio"] * total_steps), total_steps)
    trainable = lora_params + head_params
    log(f"steps/epoch={steps_per_epoch} total optimizer steps={total_steps} "
        f"(batch {tc['batch_size']} x accum {tc['grad_accum']})")

    # --------------------------------------------------------------- training
    history, best, step = [], None, 0
    hist_f = (run_dir / "history.jsonl").open("w", encoding="utf-8")
    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        t_ep, seen = time.perf_counter(), 0
        win = {"loss": [], "s": [], "e": [], "t": time.perf_counter(), "n": 0}
        ep_s, ep_e = [], []
        for i, batch in enumerate(loader):
            out = model(**batch)
            if not torch.isfinite(out["loss"]):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} batch {i}: {out['loss'].item()}")
            (out["loss"] / tc["grad_accum"]).backward()
            bs = batch["input_ids"].shape[0]
            seen += bs
            win["n"] += bs
            win["loss"].append(out["loss"].item())
            if out["n_sentiment"]:
                win["s"].append(out["sentiment_loss"].item()); ep_s.append(win["s"][-1])
            if out["n_emotion"]:
                win["e"].append(out["emotion_loss"].item()); ep_e.append(win["e"][-1])
            if (i + 1) % tc["grad_accum"] == 0 or i + 1 == len(loader):
                gnorm = torch.nn.utils.clip_grad_norm_(trainable, tc["max_grad_norm"])
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % tc["log_every_steps"] == 0 or step == total_steps:
                    el = time.perf_counter() - win["t"]
                    rec = {"type": "train", "epoch": epoch, "step": step, "loss": float(np.mean(win["loss"])),
                           "sentiment_loss": float(np.mean(win["s"])) if win["s"] else None,
                           "emotion_loss": float(np.mean(win["e"])) if win["e"] else None,
                           "grad_norm": float(gnorm), "lr_lora": sched.get_last_lr()[0],
                           "examples_per_s": round(win["n"] / el, 2), **mem()}
                    hist_f.write(json.dumps(rec) + "\n"); hist_f.flush()
                    log(f"ep{epoch} step {step}/{total_steps} loss={rec['loss']:.4f} "
                        f"(s={rec['sentiment_loss'] if rec['sentiment_loss'] is None else round(rec['sentiment_loss'], 4)} "
                        f"e={rec['emotion_loss'] if rec['emotion_loss'] is None else round(rec['emotion_loss'], 4)}) "
                        f"gnorm={rec['grad_norm']:.2f} {rec['examples_per_s']} ex/s rss={rec['rss_mb']}MB peak={rec['peak_mb']}MB")
                    win = {"loss": [], "s": [], "e": [], "t": time.perf_counter(), "n": 0}
        train_secs = time.perf_counter() - t_ep
        ev = evaluate(model, tokenizer, df_va, s_va, e_va, cfg)
        o = ev["metrics"]["overall"]
        rec = {"type": "epoch", "epoch": epoch, "train_seconds": round(train_secs, 1),
               "train_examples_per_s": round(seen / train_secs, 2),
               "train_sentiment_loss": float(np.mean(ep_s)) if ep_s else None,
               "train_emotion_loss": float(np.mean(ep_e)) if ep_e else None,
               "val_sentiment_loss": ev["sentiment_loss"], "val_emotion_loss": ev["emotion_loss"],
               "val_sentiment_acc": o["sentiment"]["accuracy"], "val_sentiment_macro_f1": o["sentiment"]["macro_f1"],
               "val_emotion_acc": o["emotion"]["accuracy"], "val_emotion_macro_f1": o["emotion"]["macro_f1"],
               "val_score": ev["score"], "eval_seconds": ev["seconds"], **mem()}
        history.append(rec)
        hist_f.write(json.dumps(rec) + "\n"); hist_f.flush()
        log(f"== epoch {epoch}: train {rec['train_seconds']}s ({rec['train_examples_per_s']} ex/s) | "
            f"val loss s={rec['val_sentiment_loss']:.4f} e={rec['val_emotion_loss']:.4f} | "
            f"val sentF1={rec['val_sentiment_macro_f1']:.4f} emoF1={rec['val_emotion_macro_f1']:.4f} score={ev['score']:.4f}")
        if best is None or ev["score"] > best["score"]:
            best = {"epoch": epoch, "score": ev["score"], "metrics": ev["metrics"], "state": trainable_state(model)}
            log(f"   new best (epoch {epoch})")
    hist_f.close()

    # ------------------------------------------------- save best + reload check
    restore_trainable_state(model, best["state"])
    model.eval()
    ckpt_dir = run_dir / "best"
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_info = save_checkpoint(model, ckpt_dir, {"run": run, "best_epoch": best["epoch"],
                                                  "selection": "validation mean(sentiment macro F1, emotion macro F1)",
                                                  "val_score": best["score"]})
    log(f"saved best checkpoint (epoch {best['epoch']}) -> {ckpt_dir.relative_to(ROOT)} "
        f"({ckpt_info['total_bytes'] / 2**20:.2f} MB)")
    probe_texts = df_va["text"].head(64).tolist()
    ref_s, ref_e = predict(model, tokenizer, probe_texts, m["max_length"], 64)
    del model, opt, sched
    reloaded = load_checkpoint(ckpt_dir)
    got_s, got_e = predict(reloaded, tokenizer, probe_texts, m["max_length"], 64)
    reload_diff = float(max(np.abs(got_s - ref_s).max(), np.abs(got_e - ref_e).max()))
    reload_ok = reload_diff < 1e-4
    log(f"reload check: max |logit diff| = {reload_diff:.2e} -> {'OK' if reload_ok else 'FAILED'}")

    # ----------------------------------------------------------------- report
    import peft
    import transformers
    report = {
        "run": run, "smoke": args.smoke, "config": cfg, "data": data_info, "parameters": params_report,
        "best_epoch": best["epoch"], "best_val_score": best["score"], "best_val_metrics": best["metrics"],
        "history": history, "checkpoint": {"dir": str(ckpt_dir.relative_to(ROOT)).replace("\\", "/"), **ckpt_info},
        "reload_check": {"max_abs_logit_diff": reload_diff, "ok": reload_ok, "texts": len(probe_texts)},
        "runtime": {"total_seconds": round(time.perf_counter() - t_start, 1), "final_mem": mem(),
                    "threads": torch.get_num_threads(), "keep_awake": awake,
                    "on_ac_power_at_start": getattr(battery, "power_plugged", None),
                    "on_ac_power": getattr(psutil.sensors_battery(), "power_plugged", None)},
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "peft": peft.__version__},
    }
    (report_dir / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (report_dir / "README.md").write_text(render_md(report), encoding="utf-8")
    log(f"report -> {report_dir.relative_to(ROOT)}; total {report['runtime']['total_seconds']} s; peak {mem()['peak_mb']} MB")
    if not reload_ok:
        sys.exit("reload check FAILED")


def fmt(x) -> str:
    return "n/a" if x is None else f"{x:.4f}"


def render_md(r: dict) -> str:
    h = headline(r["best_val_metrics"])
    o = r["best_val_metrics"]["overall"]
    p = r["parameters"]
    L = [f"# LoRA run `{r['run']}`" + (" (smoke test)" if r["smoke"] else ""), "",
         "Generated by `training/src/train.py`. Metrics are on the **validation** split, which was also used to pick "
         "the best epoch (optimistic). The test split was not used.", "",
         "## Setup", "",
         f"- Train rows: {r['data']['train_rows']:,} (sampling `{r['config']['data']['sampling']}`); validation rows: {r['data']['validation_rows']:,}",
         f"- Train emotion counts: {r['data']['train_emotion']}",
         f"- Train languages: {r['data']['train_language']}",
         f"- LoRA r={r['config']['lora']['r']} alpha={r['config']['lora']['alpha']} dropout={r['config']['lora']['dropout']} "
         f"on {r['config']['lora']['target_modules']} ({p['lora_wrapped_modules']} modules)",
         f"- Trainable parameters: **{p['trainable']:,} / {p['total']:,} ({p['trainable_pct']}%)**: {p['trainable_by_group']}",
         f"- Batch {r['config']['training']['batch_size']} × accumulation {r['config']['training']['grad_accum']}, "
         f"lr LoRA {r['config']['training']['lr']} / heads {r['config']['training']['head_lr']}, "
         f"{r['config']['training']['epochs']} epoch(s), class weighting `{r['config']['loss']['class_weighting']}`", "",
         "## Per-epoch", "",
         "| Epoch | Train s | ex/s | Train loss s / e | Val loss s / e | Val sent F1 | Val emo F1 | Score | Peak RAM MB |",
         "|---:|---:|---:|---|---|---:|---:|---:|---:|"]
    for e in r["history"]:
        L.append(f"| {e['epoch']} | {e['train_seconds']} | {e['train_examples_per_s']} | "
                 f"{fmt(e['train_sentiment_loss'])} / {fmt(e['train_emotion_loss'])} | "
                 f"{fmt(e['val_sentiment_loss'])} / {fmt(e['val_emotion_loss'])} | "
                 f"{fmt(e['val_sentiment_macro_f1'])} | {fmt(e['val_emotion_macro_f1'])} | {fmt(e['val_score'])} | {e['peak_mb']} |")
    L += ["", f"## Best checkpoint (epoch {r['best_epoch']})", "",
          f"| Sentiment acc | Sentiment macro F1 | Emotion acc | Emotion macro F1 |", "|---:|---:|---:|---:|",
          f"| {fmt(h['sentiment_accuracy'])} | {fmt(h['sentiment_macro_f1'])} | {fmt(h['emotion_accuracy'])} | {fmt(h['emotion_macro_f1'])} |",
          "", "Per-class F1 (emotion): " + ", ".join(
              f"{l}={fmt(v['f1'])}" if v["support"] else f"{l}=no support" for l, v in o["emotion"]["per_class"].items()),
          "", "Per-class F1 (sentiment): " + ", ".join(f"{l}={fmt(v['f1'])}" for l, v in o["sentiment"]["per_class"].items()),
          "", "## Checkpoint", "",
          f"- `{r['checkpoint']['dir']}`: {r['checkpoint']['total_bytes'] / 2**20:.2f} MB on disk (adapter + both heads + config; "
          "the base model is referenced, not copied)",
          f"- Files: {list(r['checkpoint']['files'])}",
          f"- Reload check (fresh base model + adapter + heads vs in-memory model, {r['reload_check']['texts']} texts): "
          f"max |logit diff| {r['reload_check']['max_abs_logit_diff']:.2e}: **{'OK' if r['reload_check']['ok'] else 'FAILED'}**",
          "", "## Runtime", "", f"- Total {r['runtime']['total_seconds']} s; final memory {r['runtime']['final_mem']}; "
          f"threads {r['runtime']['threads']}; AC power {r['runtime']['on_ac_power']}",
          f"- Versions: {r['versions']}", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
