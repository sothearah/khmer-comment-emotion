"""LoRA for the multi-task model: apply, verify, save, reload.

Checkpoint layout (one directory per saved model):
    adapter/                    PEFT LoRA adapter (adapter_config.json + adapter_model.safetensors)
    heads.safetensors           BOTH classification heads
    khmersense_config.json      label lists, base model id/revision, pooling, head settings

The adapter is not a standalone model: inference needs the exact base model
revision + adapter + both heads (see load_checkpoint).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model

from model import CONFIG_FILE, HEADS_FILE, MultiTaskConfig, MultiTaskModel

ADAPTER_DIR = "adapter"


def apply_lora(model: MultiTaskModel, r: int, alpha: int, dropout: float,
               target_modules: list[str], bias: str = "none") -> dict:
    """Wrap model.encoder with LoRA. Base encoder weights are frozen by PEFT;
    both heads stay trainable. Returns a verification report (raises on problems)."""
    names = {n.split(".")[-1] for n, m in model.encoder.named_modules() if isinstance(m, torch.nn.Linear)}
    missing = [t for t in target_modules if t not in names]
    if missing:
        raise ValueError(f"target modules {missing} not found in encoder; Linear leaf names: {sorted(names)}")
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=target_modules, bias=bias)
    model.encoder = get_peft_model(model.encoder, cfg)
    for p in list(model.sentiment_head.parameters()) + list(model.emotion_head.parameters()):
        p.requires_grad = True
    return verify_trainable(model, target_modules)


def verify_trainable(model: MultiTaskModel, target_modules: list[str]) -> dict:
    """Only LoRA matrices and the two heads may be trainable."""
    by_group: dict[str, int] = defaultdict(int)
    bad = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith(("sentiment_head.", "emotion_head.")):
            by_group[n.split(".")[0]] += p.numel()
        elif "lora_" in n:
            by_group[f"lora_{n.split('.lora_')[0].split('.')[-1]}"] += p.numel()
        else:
            bad.append(n)
    if bad:
        raise RuntimeError(f"unexpected trainable parameters: {bad[:5]}")
    wrapped = sum(1 for n, _ in model.encoder.named_modules() if n.split(".")[-1] in target_modules
                  and hasattr(model.encoder.get_submodule(n), "lora_A"))
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(by_group.values())
    for g in ("sentiment_head", "emotion_head"):
        if not by_group.get(g):
            raise RuntimeError(f"{g} is not trainable")
    return {
        "trainable_by_group": dict(by_group),
        "trainable": trainable,
        "total": total,
        "trainable_pct": round(100 * trainable / total, 4),
        "lora_wrapped_modules": wrapped,
        "encoder_base_frozen": all(not p.requires_grad for n, p in model.encoder.named_parameters() if "lora_" not in n),
    }


def trainable_state(model: MultiTaskModel) -> dict[str, torch.Tensor]:
    """Small in-memory snapshot of everything that trains (LoRA + heads)."""
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def restore_trainable_state(model: MultiTaskModel, state: dict[str, torch.Tensor]) -> None:
    params = dict(model.named_parameters())
    with torch.no_grad():
        for n, v in state.items():
            params[n].copy_(v)


def save_checkpoint(model: MultiTaskModel, out_dir: str | Path, metadata: dict | None = None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(out / ADAPTER_DIR)
    model.save_heads(out, metadata)
    if metadata:
        (out / "checkpoint_metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    files = {str(p.relative_to(out)).replace("\\", "/"): p.stat().st_size for p in out.rglob("*") if p.is_file()}
    for required in (f"{ADAPTER_DIR}/adapter_model.safetensors", f"{ADAPTER_DIR}/adapter_config.json", HEADS_FILE, CONFIG_FILE):
        if required not in files:
            raise RuntimeError(f"checkpoint incomplete: {required} missing")
    return {"files": files, "total_bytes": sum(files.values())}


def load_checkpoint(ckpt_dir: str | Path, local_files_only: bool = True, encoder=None) -> MultiTaskModel:
    """Base model (exact revision from config) + LoRA adapter + both heads."""
    ckpt = Path(ckpt_dir)
    cfg = MultiTaskConfig.from_json(ckpt / CONFIG_FILE)
    if encoder is None:
        from transformers import AutoModel
        encoder = AutoModel.from_pretrained(cfg.base_model, revision=cfg.base_revision,
                                            local_files_only=local_files_only, add_pooling_layer=False)
    model = MultiTaskModel(PeftModel.from_pretrained(encoder, ckpt / ADAPTER_DIR), cfg)
    model.load_heads(ckpt)
    return model.eval()
