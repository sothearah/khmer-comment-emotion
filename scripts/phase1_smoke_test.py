"""Phase 1 smoke test: environment, model loading, tokenization, CPU memory/latency.

Run:  .venv\\Scripts\\python.exe scripts\\phase1_smoke_test.py
Writes: evaluation/benchmarks/phase1_smoke_test.json

This is a measurement script only. The LoRA probe at the end uses throwaway
linear heads and a dummy loss to measure memory/time of one training step;
it is NOT the project's model or training code (that is Phase 3/4).
"""

from __future__ import annotations

import gc
import json
import os
import platform
import statistics
import sys
import time
import unicodedata
from pathlib import Path

import psutil
import torch

sys.stdout.reconfigure(encoding="utf-8")

MODEL_ID = "FacebookAI/xlm-roberta-base"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evaluation" / "benchmarks" / "phase1_smoke_test.json"
PROC = psutil.Process(os.getpid())

# Illustrative test sentences (not training data).
EXAMPLES = {
    "khmer": [
        "ខ្ញុំសប្បាយចិត្តណាស់",  # I am very happy
        "ថ្ងៃនេះធម្មតា",  # Today is ordinary
        "ខ្ញុំបារម្ភអំពីការប្រឡងថ្ងៃស្អែក។",  # I'm worried about tomorrow's exam.
        "សេវាកម្មនៅហាងនេះយឺតពេក ខ្ញុំខឹងណាស់!",  # Service here is too slow, I'm very angry!
    ],
    "english": [
        "I am very disappointed",
        "I am worried about tomorrow",
        "What a surprise, I didn't expect that at all!",
    ],
    "mixed": [
        "ថ្ងៃនេះ so amazing",
        "Meeting នេះ boring ណាស់",
        "ខ្ញុំ stress ពេក because of deadline",
        "Wow ម្ហូបនេះឆ្ងាញ់ណាស់ 😋",
    ],
}


def mem() -> dict:
    mi = PROC.memory_info()
    vm = psutil.virtual_memory()
    return {
        "rss_mb": round(mi.rss / 2**20, 1),
        "peak_wset_mb": round(getattr(mi, "peak_wset", mi.rss) / 2**20, 1),
        "system_available_mb": round(vm.available / 2**20, 1),
    }


def section(title: str) -> None:
    print(f"\n=== {title} ===")


report: dict = {"model_id": MODEL_ID}

# ---------------------------------------------------------------- environment
section("Environment")
import peft  # noqa: E402
import transformers  # noqa: E402

env = {
    "python": sys.version.split()[0],
    "platform": platform.platform(),
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "peft": peft.__version__,
    "cuda_available": torch.cuda.is_available(),
    "xpu_available": bool(getattr(torch, "xpu", None) and torch.xpu.is_available()),
    "mkldnn_available": torch.backends.mkldnn.is_available(),
    "mkl_available": torch.backends.mkl.is_available(),
    "torch_num_threads_default": torch.get_num_threads(),
    "cpu_physical_cores": psutil.cpu_count(logical=False),
    "cpu_logical_cores": psutil.cpu_count(logical=True),
    "ram_total_gb": round(psutil.virtual_memory().total / 2**30, 2),
    "on_ac_power": (lambda b: None if b is None else b.power_plugged)(psutil.sensors_battery()),
}
for k, v in env.items():
    print(f"{k:28s} {v}")
report["environment"] = env
report["memory_baseline"] = mem()
print("memory baseline:", report["memory_baseline"])

# ------------------------------------------------------------------ tokenizer
section("Tokenizer")
from transformers import AutoModel, AutoTokenizer  # noqa: E402

t0 = time.perf_counter()
tok = AutoTokenizer.from_pretrained(MODEL_ID)
report["tokenizer"] = {
    "class": type(tok).__name__,
    "is_fast": tok.is_fast,
    "vocab_size": tok.vocab_size,
    "unk_token": tok.unk_token,
    "unk_token_id": tok.unk_token_id,
    "model_max_length": tok.model_max_length,
    "load_seconds": round(time.perf_counter() - t0, 2),
}
print(report["tokenizer"])
report["memory_after_tokenizer"] = mem()

tok_results = []
for lang, texts in EXAMPLES.items():
    for text in texts:
        enc = tok(text, add_special_tokens=True)
        ids = enc["input_ids"]
        pieces = tok.convert_ids_to_tokens(ids)
        decoded = tok.decode(ids, skip_special_tokens=True)
        n_unk = sum(1 for i in ids if i == tok.unk_token_id)
        # The XLM-R sentencepiece model applies NFKC; compare against that too.
        exact = decoded == text
        nfkc_match = decoded == unicodedata.normalize("NFKC", text)
        row = {
            "language": lang,
            "text": text,
            "n_chars": len(text),
            "n_tokens_with_specials": len(ids),
            "n_unk": n_unk,
            "roundtrip_exact": exact,
            "roundtrip_nfkc": nfkc_match,
            "decoded": decoded,
            "pieces": pieces,
        }
        tok_results.append(row)
        flag = "OK" if exact else ("OK(NFKC)" if nfkc_match else "MISMATCH")
        print(f"[{lang:7s}] tokens={len(ids):3d} unk={n_unk} roundtrip={flag:8s} | {text}")
        print(f"          {pieces}")
        if not exact:
            print(f"          decoded: {decoded!r}")
report["tokenization"] = tok_results

# ---------------------------------------------------------------------- model
section("Model load (CPU, fp32)")
t0 = time.perf_counter()
model = AutoModel.from_pretrained(MODEL_ID)
model.eval()
load_s = time.perf_counter() - t0

n_params = sum(p.numel() for p in model.parameters())
param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
emb_params = model.embeddings.word_embeddings.weight.numel()

# Resolve the exact revision that was loaded from the local cache.
revision = None
cache_size_mb = None
try:
    from huggingface_hub import scan_cache_dir

    for repo in scan_cache_dir().repos:
        if repo.repo_id == MODEL_ID:
            revs = sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True)
            revision = revs[0].commit_hash if revs else None
            cache_size_mb = round(repo.size_on_disk / 2**20, 1)
except Exception as e:  # pragma: no cover - informational only
    print("cache scan failed:", e)

report["model"] = {
    "class": type(model).__name__,
    "revision": revision,
    "hf_cache_repo_size_mb": cache_size_mb,
    "load_seconds": round(load_s, 2),
    "total_params": n_params,
    "word_embedding_params": emb_params,
    "word_embedding_share": round(emb_params / n_params, 4),
    "fp32_param_memory_mb": round(param_bytes / 2**20, 1),
    "hidden_size": model.config.hidden_size,
    "num_layers": model.config.num_hidden_layers,
    "num_heads": model.config.num_attention_heads,
    "max_position_embeddings": model.config.max_position_embeddings,
    "dtype": str(next(model.parameters()).dtype),
}
for k, v in report["model"].items():
    print(f"{k:28s} {v}")
report["memory_after_model_load"] = mem()
print("memory after model load:", report["memory_after_model_load"])

# Module names for LoRA targeting.
linear_names = sorted({n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)})
qv_paths = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in ("query", "value")]
report["module_inspection"] = {
    "linear_leaf_names": linear_names,
    "query_value_linear_count": len(qv_paths),
    "query_value_examples": qv_paths[:2],
}
section("Linear module leaf names (LoRA targets)")
print(linear_names)
print(f"query/value Linear modules: {len(qv_paths)}  e.g. {qv_paths[:2]}")

# ------------------------------------------------------------ inference speed
section("CPU inference latency (batch=1, no grad)")


def bench(text: str, max_length: int, threads: int, runs: int = 15) -> float:
    torch.set_num_threads(threads)
    enc = tok(text, return_tensors="pt", truncation=True, max_length=max_length, padding="max_length")
    with torch.inference_mode():
        for _ in range(3):
            model(**enc)
        times = []
        for _ in range(runs):
            t = time.perf_counter()
            out = model(**enc)
            times.append((time.perf_counter() - t) * 1000)
    assert out.last_hidden_state.shape == (1, max_length, model.config.hidden_size)
    return statistics.median(times)


default_threads = env["torch_num_threads_default"]
thread_options = sorted({4, 6, 8, default_threads})
latency = {}
sample = EXAMPLES["mixed"][2]
for th in thread_options:
    ms = bench(sample, 96, th)
    latency[f"threads_{th}_len96_ms"] = round(ms, 1)
    print(f"threads={th:2d} seq_len=96 padded  median={ms:7.1f} ms")
torch.set_num_threads(default_threads)
for L in (64, 128):
    ms = bench(sample, L, default_threads)
    latency[f"threads_{default_threads}_len{L}_ms"] = round(ms, 1)
    print(f"threads={default_threads:2d} seq_len={L:3d} padded  median={ms:7.1f} ms")
report["inference_latency"] = latency

# Batched inference with dynamic padding (pad to longest in batch), the
# realistic setting for analysing many pasted comments at once.
section("Batched inference throughput (dynamic padding)")
all_texts = [t for ts in EXAMPLES.values() for t in ts]
comments = (all_texts * 10)[:100]  # 100 short comment-like texts
batch_tp = {}
for th in (6, 8):
    torch.set_num_threads(th)
    for bs in (16, 32):
        with torch.inference_mode():
            enc = tok(comments[:bs], return_tensors="pt", truncation=True, max_length=96, padding=True)
            model(**enc)  # warm-up
            t = time.perf_counter()
            for i in range(0, len(comments), bs):
                enc = tok(comments[i : i + bs], return_tensors="pt", truncation=True, max_length=96, padding=True)
                model(**enc)
            el = time.perf_counter() - t
        batch_tp[f"threads_{th}_bs{bs}"] = {
            "texts": len(comments),
            "seconds": round(el, 2),
            "texts_per_second": round(len(comments) / el, 1),
        }
        print(f"threads={th} batch={bs:2d}  {len(comments)} texts in {el:.2f}s  ({len(comments)/el:.1f} texts/s)")
report["batched_inference"] = batch_tp
torch.set_num_threads(default_threads)
report["memory_after_inference"] = mem()
print("memory after inference:", report["memory_after_inference"])

# ------------------------------------------------- LoRA training-step probe
section("LoRA one-step training probe (measurement only)")
from peft import LoraConfig, get_peft_model  # noqa: E402

torch.set_num_threads(default_threads)
lora_cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.1, target_modules=["query", "value"], bias="none")
peft_model = get_peft_model(model, lora_cfg)
# Throwaway heads: 3 sentiment classes, 7 emotion classes.
h = model.config.hidden_size
sent_head = torch.nn.Linear(h, 3)
emo_head = torch.nn.Linear(h, 7)

lora_trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
head_params = sum(p.numel() for p in [*sent_head.parameters(), *emo_head.parameters()])
frozen_check = all(
    not p.requires_grad for n, p in peft_model.named_parameters() if "lora_" not in n
)
total_all = sum(p.numel() for p in peft_model.parameters()) + head_params
probe = {
    "lora_trainable_params": lora_trainable,
    "head_params": head_params,
    "trainable_total": lora_trainable + head_params,
    "trainable_pct_of_all": round(100 * (lora_trainable + head_params) / total_all, 3),
    "all_non_lora_encoder_params_frozen": frozen_check,
    "lora_modules_wrapped": sum(1 for n, _ in peft_model.named_modules() if n.endswith("query.lora_A") or n.endswith("value.lora_A")),
    "steps": [],
    "note": "Peak working set is monotonic; configs run smallest-first so each peak approximates that config's need.",
}
print(f"LoRA trainable: {lora_trainable:,}  heads: {head_params:,}  pct of all: {probe['trainable_pct_of_all']}%")
print(f"non-LoRA encoder params frozen: {frozen_check};  wrapped q/v modules: {probe['lora_modules_wrapped']}")

params = [p for p in peft_model.parameters() if p.requires_grad] + list(sent_head.parameters()) + list(emo_head.parameters())
opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)
peft_model.train()


def train_step(batch_size: int, seq_len: int, grad_ckpt: bool, repeats: int = 3, threads: int | None = None) -> dict:
    torch.set_num_threads(threads or default_threads)
    if grad_ckpt:
        peft_model.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        peft_model.base_model.model.enable_input_require_grads()
    texts = [sample] * batch_size
    enc = tok(texts, return_tensors="pt", truncation=True, max_length=seq_len, padding="max_length")
    ys = torch.zeros(batch_size, dtype=torch.long)
    ye = torch.zeros(batch_size, dtype=torch.long)
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        out = peft_model(**enc)
        cls = out.last_hidden_state[:, 0]
        loss = torch.nn.functional.cross_entropy(sent_head(cls), ys) + torch.nn.functional.cross_entropy(emo_head(cls), ye)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        times.append(time.perf_counter() - t)
    if grad_ckpt:
        peft_model.base_model.model.gradient_checkpointing_disable()
    gc.collect()
    m = mem()
    row = {
        "threads": torch.get_num_threads(),
        "batch_size": batch_size,
        "seq_len": seq_len,
        "gradient_checkpointing": grad_ckpt,
        "step_seconds_median": round(statistics.median(times[1:] if len(times) > 1 else times), 3),
        "examples_per_second": round(batch_size / statistics.median(times[1:] if len(times) > 1 else times), 2),
        "loss_finite": bool(torch.isfinite(loss).item()),
        **m,
    }
    print(
        f"threads={row['threads']:2d} bs={batch_size} len={seq_len} ckpt={grad_ckpt!s:5s}  step={row['step_seconds_median']:.3f}s "
        f"({row['examples_per_second']} ex/s)  rss={m['rss_mb']} MB  peak={m['peak_wset_mb']} MB  sys_avail={m['system_available_mb']} MB"
    )
    return row


for bs, L, ck in [(1, 96, False), (4, 96, False), (8, 96, False), (8, 128, False), (16, 128, False)]:
    probe["steps"].append(train_step(bs, L, ck))
# Recommended thread count (8) for comparison with the default.
for bs, L in [(1, 96), (8, 96)]:
    probe["steps"].append(train_step(bs, L, False, threads=8))
# Gradient-checkpointing compatibility check (memory comparison is confounded by the monotonic peak, so we report speed + compatibility only).
try:
    probe["steps"].append(train_step(8, 128, True))
    probe["gradient_checkpointing_compatible"] = True
except Exception as e:
    probe["gradient_checkpointing_compatible"] = False
    probe["gradient_checkpointing_error"] = repr(e)
    print("gradient checkpointing failed:", e)

report["lora_probe"] = probe
report["memory_final"] = mem()

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
section("Done")
print(f"Report written to {OUT}")
