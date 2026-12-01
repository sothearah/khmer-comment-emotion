"""Export a trained checkpoint as a compact, self-contained inference package.

Run:
  .venv\\Scripts\\python.exe -I training\\src\\export_model.py \\
      --checkpoint training/outputs/lora_runs/lora_2k/best --out models/khmersense-lora [--trim none]

Steps
  1. Load base XLM-R (exact revision) + LoRA adapter + both heads.
  2. Merge LoRA into the encoder weights (the app then needs no `peft`).
  3. Optionally trim the vocabulary (rule "khmer_ascii", see vocab_trim.py).
  4. Verify: exported model vs untrimmed merged model on validation texts
     plus Khmer/mixed examples; report max |logit diff| and texts that lost tokens.
  5. Save: encoder/ (safetensors + config), heads.safetensors,
     khmersense_config.json, token_id_map.npy, tokenizer/, export_manifest.json.

Package loading for inference: load_package() below (torch + transformers only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import CONFIG_FILE, MultiTaskConfig, MultiTaskModel  # noqa: E402
from quantize import QUANT_FILE, build_quantized_encoder, quantize_encoder, quantized_tensors  # noqa: E402
from vocab_trim import (  # noqa: E402
    FastTokenizer, TrimmedTokenizer, build_id_map, select_token_ids, trim_embeddings, trim_tokenizer_json,
)

ROOT = Path(__file__).resolve().parents[2]

VERIFY_EXTRA = [
    "ខ្ញុំសប្បាយចិត្តណាស់", "ថ្ងៃនេះធម្មតា", "ខ្ញុំបារម្ភអំពីការប្រឡងថ្ងៃស្អែក។",
    "សេវាកម្មនៅហាងនេះយឺតពេក ខ្ញុំខឹងណាស់!", "ថ្ងៃនេះ so amazing", "Meeting នេះ boring ណាស់",
    "ខ្ញុំ stress ពេក because of deadline", "Wow ម្ហូបនេះឆ្ងាញ់ណាស់ 😋", "café naïve résumé — “quotes” …",
    "Price 5$ 50% off!!! 🔥🔥", "ខ្ញុំ​សប្បាយ", "Ça va? Très bien 👍",
    "สวัสดีครับ", "你好世界",  # other scripts: expected to lose tokens (documented)
]


# Package loading lives in runtime.py (shared with the app); re-exported here.
from runtime import Package, load_package  # noqa: E402,F401


# ------------------------------------------------------------------- export
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def batched_logits(model, encode, texts: list[str], bs: int = 64):
    s_all, e_all, d_all = [], [], []
    for i in range(0, len(texts), bs):
        enc = encode(texts[i : i + bs])
        out = model(enc["input_ids"], enc["attention_mask"])
        s_all.append(out["sentiment_logits"]); e_all.append(out["emotion_logits"]); d_all.append(enc["dropped_tokens"])
    return torch.cat(s_all), torch.cat(e_all), torch.cat(d_all)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trim", choices=["khmer_ascii", "none"], default="khmer_ascii")
    ap.add_argument("--quantize", choices=["none", "int8"], default="none")
    ap.add_argument("--verify-rows", type=int, default=1000, help="validation texts used for verification")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.perf_counter()

    import pandas as pd
    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer

    ckpt, out = ROOT / args.checkpoint, ROOT / args.out
    cfg = MultiTaskConfig.from_json(ckpt / CONFIG_FILE)
    tok = AutoTokenizer.from_pretrained(cfg.base_model, revision=cfg.base_revision, local_files_only=True)
    base = AutoModel.from_pretrained(cfg.base_model, revision=cfg.base_revision, local_files_only=True,
                                     add_pooling_layer=False)
    peft_enc = PeftModel.from_pretrained(base, ckpt / "adapter")
    model = MultiTaskModel(peft_enc, cfg).eval()
    model.load_heads(ckpt)

    val = pd.read_parquet(ROOT / "training/data/splits/validation.parquet")
    texts = val["text"].head(args.verify_rows).tolist() + VERIFY_EXTRA

    def raw_encode(ts):
        e = tok(ts, padding="longest", truncation=True, max_length=cfg.max_length, return_tensors="pt")
        return {"input_ids": e["input_ids"], "attention_mask": e["attention_mask"],
                "dropped_tokens": torch.zeros(len(ts), dtype=torch.long)}

    ref_s, ref_e, _ = batched_logits(model, raw_encode, texts)  # LoRA model, unmerged, full vocab
    print(f"reference logits computed on {len(texts)} texts")

    # Merge LoRA -> plain encoder.
    model.encoder = peft_enc.merge_and_unload()
    merged_s, merged_e, _ = batched_logits(model, raw_encode, texts)
    merge_diff = float(max((merged_s - ref_s).abs().max(), (merged_e - ref_e).abs().max()))
    print(f"merge check: max |logit diff| = {merge_diff:.2e}")

    verification = {"texts": len(texts), "validation_rows": min(args.verify_rows, len(val)),
                    "merge_max_abs_logit_diff": merge_diff}
    full_vocab = len(tok)
    if args.trim != "none":
        kept = select_token_ids(tok, args.trim)
        id_map = build_id_map(kept, full_vocab)
        trim_embeddings(model.encoder, kept)
        ttok = TrimmedTokenizer(tok, id_map)
        tr_s, tr_e, dropped = batched_logits(model, lambda ts: ttok(ts, cfg.max_length), texts)
        clean = dropped == 0
        diff_clean = float(max((tr_s[clean] - merged_s[clean]).abs().max(), (tr_e[clean] - merged_e[clean]).abs().max()))
        same_pred = bool(((tr_s.argmax(1) == merged_s.argmax(1)) & (tr_e.argmax(1) == merged_e.argmax(1)))[clean].all())
        lost = [{"text": t, "dropped_tokens": int(d)} for t, d in zip(texts, dropped.tolist()) if d > 0]
        verification.update({
            "trim_rule": args.trim, "kept_vocab": int(len(kept)), "full_vocab": full_vocab,
            "texts_without_dropped_tokens": int(clean.sum()),
            "max_abs_logit_diff_on_those_texts": diff_clean,
            "identical_predictions_on_those_texts": same_pred,
            "texts_with_dropped_tokens": lost,
        })
        print(f"trim: kept {len(kept):,}/{full_vocab:,} tokens; {int(clean.sum())}/{len(texts)} texts unaffected, "
              f"max |logit diff| {diff_clean:.2e}, identical predictions={same_pred}")
        print(f"texts that lost tokens: {lost}")
        assert diff_clean < 1e-4 and same_pred, "trimmed model diverges on texts with no dropped tokens"

    # Reference outputs the saved package must reproduce.
    pkg_s, pkg_e = (tr_s, tr_e) if args.trim != "none" else (merged_s, merged_e)
    if args.quantize == "int8":
        # Unlike trimming, int8 changes outputs: report the change, don't assert equality.
        model.encoder = quantize_encoder(model.encoder)
        enc_fn = (lambda ts: ttok(ts, cfg.max_length)) if args.trim != "none" else raw_encode
        q_s, q_e, _ = batched_logits(model, enc_fn, texts)
        verification["int8_vs_fp32"] = {
            "texts": len(texts),
            "sentiment_prediction_agreement": float((q_s.argmax(1) == pkg_s.argmax(1)).float().mean()),
            "emotion_prediction_agreement": float((q_e.argmax(1) == pkg_e.argmax(1)).float().mean()),
            "sentiment_max_abs_prob_diff": float((q_s.softmax(-1) - pkg_s.softmax(-1)).abs().max()),
            "emotion_max_abs_prob_diff": float((q_e.softmax(-1) - pkg_e.softmax(-1)).abs().max()),
            "quantized_engine": torch.backends.quantized.engine,
        }
        print(f"int8 vs fp32: {verification['int8_vs_fp32']}")
        pkg_s, pkg_e = q_s, q_e

    # Save package.
    if out.exists():
        shutil.rmtree(out)
    (out / "encoder").mkdir(parents=True)
    if args.quantize == "int8":
        from safetensors.torch import save_file
        model.encoder.config.save_pretrained(out / "encoder")
        save_file(quantized_tensors(model.encoder), out / "encoder" / QUANT_FILE)
    else:
        model.encoder.save_pretrained(out / "encoder", safe_serialization=True)
    model.save_heads(out)
    tok.save_pretrained(out / "tokenizer")
    if args.trim != "none":
        # Replace the saved tokenizer.json with the trimmed vocabulary and prove
        # its ids equal the id-map remapping on every dataset text.
        tj_path = out / "tokenizer" / "tokenizer.json"
        tj = json.loads(tj_path.read_text(encoding="utf-8"))
        tj_path.write_text(json.dumps(trim_tokenizer_json(tj, kept, id_map), ensure_ascii=False), encoding="utf-8")
        ftok = FastTokenizer(tj_path, cfg.max_length)
        all_texts = texts + pd.concat(
            [pd.read_parquet(ROOT / f"training/data/splits/{s}.parquet")["text"] for s in ("train", "validation", "test")]
        ).tolist()
        # Per text: identical ids, or (only for texts that lost tokens to <unk>
        # anyway) a different segmentation, or an exact Unigram-score TIE that
        # the renumbered vocabulary breaks differently. Anything else fails.
        scores = np.array([s for _, s in tj["model"]["vocab"]], dtype=np.float64)

        def seg_score(new_ids: list[int]) -> float:
            return float(sum(scores[kept[i]] for i in new_ids if i > 3))

        stats = {"identical": 0, "differs_text_had_dropped_tokens": 0, "differs_exact_score_tie": 0}
        ties, failures = [], []
        for i in range(0, len(all_texts), 256):
            chunk = all_texts[i : i + 256]
            a, b = ftok(chunk), ttok(chunk, cfg.max_length)
            if a["input_ids"].shape == b["input_ids"].shape and torch.equal(a["input_ids"], b["input_ids"]):
                stats["identical"] += len(chunk)
                continue
            for t in chunk:
                x, y = ftok([t])["input_ids"][0].tolist(), ttok([t], cfg.max_length)
                if x == y["input_ids"][0].tolist():
                    stats["identical"] += 1
                elif y["dropped_tokens"].item() > 0:
                    stats["differs_text_had_dropped_tokens"] += 1
                elif abs(seg_score(x) - seg_score(y["input_ids"][0].tolist())) < 1e-6:
                    stats["differs_exact_score_tie"] += 1
                    ties.append(t)
                else:
                    failures.append(t)
        tie_same_pred = None
        if ties:
            fs, fe, _ = batched_logits(model, ftok, ties)
            rs_, re2, _ = batched_logits(model, lambda ts: ttok(ts, cfg.max_length), ties)
            tie_same_pred = bool(((fs.argmax(1) == rs_.argmax(1)) & (fe.argmax(1) == re2.argmax(1))).all())
        verification["trimmed_tokenizer"] = {"texts_checked": len(all_texts), **stats,
                                             "tie_examples": ties[:10], "tie_same_predictions": tie_same_pred,
                                             "failures": failures[:10]}
        print(f"trimmed tokenizer over {len(all_texts):,} texts: {stats}; ties give same predictions: {tie_same_pred}")
        assert not failures, f"trimmed tokenizer changed segmentation of clean texts: {failures[:3]}"
    files = {str(p.relative_to(out)).replace("\\", "/"): {"bytes": p.stat().st_size}
             for p in sorted(out.rglob("*")) if p.is_file()}
    for f, info in files.items():
        if f.endswith((".safetensors", ".npy")):
            info["sha256"] = sha256(out / f)
    manifest = {
        "source_checkpoint": args.checkpoint.replace("\\", "/"),
        "base_model": cfg.base_model, "base_revision": cfg.base_revision,
        "lora_merged": True, "trim": args.trim,
        "quantization": "int8_dynamic" if args.quantize == "int8" else "none",
        "verification": verification,
        "files": files, "total_bytes": sum(v["bytes"] for v in files.values()),
        "exported_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out / "export_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Round-trip: reload the saved package and compare with the in-memory model.
    pkg = load_package(out)
    rs, re_, _ = pkg.logits(texts[:64])
    rt = float(max((rs - pkg_s[:64]).abs().max(), (re_ - pkg_e[:64]).abs().max()))
    manifest["verification"]["package_reload_max_abs_logit_diff"] = rt
    (out / "export_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"package reload check: max |logit diff| = {rt:.2e}")
    print(f"exported -> {out.relative_to(ROOT)}  ({manifest['total_bytes'] / 2**20:.1f} MB) in {time.perf_counter() - t0:.0f}s")
    assert rt < 1e-4


if __name__ == "__main__":
    main()
