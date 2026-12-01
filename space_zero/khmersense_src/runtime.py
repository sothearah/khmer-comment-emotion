"""Inference runtime: load an exported KhmerSense package with minimal RAM.

Package formats (directory layout under <package>/encoder/):
  standard : model.safetensors + config.json            (from_pretrained)
  int8     : encoder_int8.safetensors + config.json     (export --quantize int8)
  compact  : encoder_rest.safetensors + word_embeddings.npy + config.json

"compact" keeps every weight in fp32 (outputs are bit-identical to "standard")
but memory-maps the word-embedding table (~299 MB for the trimmed vocabulary)
copy-on-write from disk. Each text reads only a few dozen of its ~102k rows,
so only those pages enter RAM. All other weights are loaded normally.

Only needs: torch, numpy, safetensors, tokenizers, transformers (config +
model class) and the project's model / vocab_trim / quantize modules.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from model import CONFIG_FILE, MultiTaskConfig, MultiTaskModel
from vocab_trim import FastTokenizer

EMB_FILE = "word_embeddings.npy"
REST_FILE = "encoder_rest.safetensors"
EMB_KEY = "embeddings.word_embeddings.weight"


# ------------------------------------------------------------- compact format
def save_compact_encoder(encoder: nn.Module, out_dir: str | Path) -> None:
    from safetensors.torch import save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / EMB_FILE, encoder.embeddings.word_embeddings.weight.detach().cpu().numpy().astype(np.float32))
    rest = {k: v.detach().contiguous() for k, v in encoder.state_dict().items() if k != EMB_KEY}
    save_file(rest, out / REST_FILE)
    encoder.config.save_pretrained(out)


def _assign(module: nn.Module, key: str, value: torch.Tensor) -> None:
    mod_name, attr = key.rsplit(".", 1) if "." in key else ("", key)
    mod = module.get_submodule(mod_name)
    if attr in mod._parameters:
        mod._parameters[attr] = nn.Parameter(value, requires_grad=False)
    elif attr in mod._buffers:
        mod._buffers[attr] = value
    else:
        raise RuntimeError(f"unexpected tensor: {key}")


def load_compact_encoder(encoder_dir: str | Path) -> nn.Module:
    from safetensors.torch import load_file
    from transformers import XLMRobertaConfig, XLMRobertaModel

    d = Path(encoder_dir)
    cfg = XLMRobertaConfig.from_pretrained(d)
    with torch.device("meta"):  # no fp32 allocation for the skeleton
        enc = XLMRobertaModel(cfg, add_pooling_layer=False)
    for k, v in load_file(d / REST_FILE).items():
        _assign(enc, k, v)
    emb = np.load(d / EMB_FILE, mmap_mode="c")  # copy-on-write map: pages load on first read
    if emb.shape != (cfg.vocab_size, cfg.hidden_size):
        raise RuntimeError(f"embedding shape {emb.shape} != ({cfg.vocab_size}, {cfg.hidden_size})")
    _assign(enc, EMB_KEY, torch.from_numpy(emb))
    e = enc.embeddings
    if hasattr(e, "position_ids"):
        e.register_buffer("position_ids", torch.arange(cfg.max_position_embeddings).expand((1, -1)), persistent=False)
    if hasattr(e, "token_type_ids"):
        e.register_buffer("token_type_ids", torch.zeros((1, cfg.max_position_embeddings), dtype=torch.long),
                          persistent=False)
    meta = [n for n, t in list(enc.named_parameters()) + list(enc.named_buffers()) if t.is_meta]
    if meta:
        raise RuntimeError(f"tensors missing from compact package: {meta[:5]}")
    return enc.eval()


# ------------------------------------------------------------------- package
class Package:
    """Inference-ready model + tokenizer from an exported directory."""

    def __init__(self, path: str | Path):
        p = Path(path)
        self.path = p
        self.manifest = json.loads((p / "export_manifest.json").read_text(encoding="utf-8"))
        self.cfg = MultiTaskConfig.from_json(p / CONFIG_FILE)
        enc_dir = p / "encoder"
        if (enc_dir / EMB_FILE).exists():
            self.format = "compact"
            encoder = load_compact_encoder(enc_dir)
        elif self.manifest.get("quantization") == "int8_dynamic":
            from safetensors.torch import load_file

            from quantize import QUANT_FILE, build_quantized_encoder
            self.format = "int8"
            encoder = build_quantized_encoder(enc_dir, load_file(enc_dir / QUANT_FILE))
        else:
            from transformers import XLMRobertaModel
            self.format = "standard"
            encoder = XLMRobertaModel.from_pretrained(enc_dir, add_pooling_layer=False)
        self.model = MultiTaskModel(encoder, self.cfg).eval()
        self.model.load_heads(p)
        self.tokenizer = FastTokenizer(p / "tokenizer" / "tokenizer.json", self.cfg.max_length)

    def encode(self, texts: list[str]) -> dict:
        """'dropped_tokens' = <unk> tokens per text (characters outside the vocabulary)."""
        return self.tokenizer(texts)

    @torch.inference_mode()
    def logits(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        enc = self.encode(texts)
        out = self.model(enc["input_ids"], enc["attention_mask"])
        return out["sentiment_logits"], out["emotion_logits"], enc["dropped_tokens"]


def load_package(path: str | Path) -> Package:
    return Package(path)
