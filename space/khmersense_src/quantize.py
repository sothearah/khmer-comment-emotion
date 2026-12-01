"""Int8 dynamic quantization of the encoder's Linear layers (inference only).

* Weights of every nn.Linear in the encoder -> int8, per-output-channel scales
  (torch.ao dynamic quantization; activations are quantized on the fly).
* Embeddings, LayerNorms and the two classification heads stay fp32.
* Saved as plain tensors in safetensors (no pickle): for each quantized Linear
  `<name>.qweight_int8 / .qweight_scales / .qweight_zero_points / .qweight_axis / .bias`.
* build_quantized_encoder() constructs the model on the `meta` device and assigns
  the loaded tensors directly, so loading never allocates a full fp32 copy
  (the app's PEAK RAM is what the <1 GB target measures).

Note: torch.ao quantized tensors are deprecated upstream (PyTorch issue 184982);
they work with the pinned torch==2.15.0. ONNX Runtime int8 is the long-term path.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.ao.nn.quantized.dynamic as nnqd
from torch import nn

QUANT_FILE = "encoder_int8.safetensors"
_Q_SUFFIXES = (".qweight_int8", ".qweight_scales", ".qweight_zero_points", ".qweight_axis")


def quantize_encoder(encoder: nn.Module) -> nn.Module:
    from torch.ao.quantization import per_channel_dynamic_qconfig, quantize_dynamic

    return quantize_dynamic(encoder, {nn.Linear: per_channel_dynamic_qconfig}, dtype=torch.qint8, inplace=False)


def quantized_tensors(qenc: nn.Module) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    qnames = set()
    for name, mod in qenc.named_modules():
        if isinstance(mod, nnqd.Linear):
            qnames.add(name)
            w, b = mod._packed_params._weight_bias()
            if w.qscheme() != torch.per_channel_affine:
                raise ValueError(f"{name}: expected per-channel weights, got {w.qscheme()}")
            out[f"{name}.qweight_int8"] = w.int_repr().contiguous()
            out[f"{name}.qweight_scales"] = w.q_per_channel_scales().contiguous()
            out[f"{name}.qweight_zero_points"] = w.q_per_channel_zero_points().contiguous()
            out[f"{name}.qweight_axis"] = torch.tensor([w.q_per_channel_axis()])
            if b is not None:
                out[f"{name}.bias"] = b.detach().contiguous()
    for k, v in qenc.state_dict().items():
        owner = k.rsplit(".", 1)[0]
        if not isinstance(v, torch.Tensor) or "_packed_params" in k or owner in qnames or owner.rsplit(".", 1)[0] in qnames:
            continue
        out[k] = v.detach().contiguous()
    return out


def _swap_linear_to_quantized(module: nn.Module) -> list[str]:
    names = []
    for parent_name, parent in list(module.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                q = nnqd.Linear(child.in_features, child.out_features, bias_=child.bias is not None, dtype=torch.qint8)
                setattr(parent, child_name, q)
                names.append(f"{parent_name}.{child_name}" if parent_name else child_name)
    return names


def build_quantized_encoder(encoder_dir: str | Path, tensors: dict[str, torch.Tensor]) -> nn.Module:
    """Rebuild an int8 XLM-R encoder from its config dir + quantized_tensors() output."""
    from transformers import XLMRobertaConfig, XLMRobertaModel

    cfg = XLMRobertaConfig.from_pretrained(encoder_dir)
    with torch.device("meta"):
        enc = XLMRobertaModel(cfg, add_pooling_layer=False)
    qnames = _swap_linear_to_quantized(enc)

    for name in qnames:
        mod = enc.get_submodule(name)
        qw = torch._make_per_channel_quantized_tensor(
            tensors[f"{name}.qweight_int8"], tensors[f"{name}.qweight_scales"],
            tensors[f"{name}.qweight_zero_points"], int(tensors[f"{name}.qweight_axis"][0]))
        mod.set_weight_bias(qw, tensors.get(f"{name}.bias"))

    # Assign fp32 tensors (embeddings, LayerNorms, persistent buffers) directly onto
    # the meta-initialised modules: no copy, no full fp32 allocation. (Using
    # load_state_dict would also visit the quantized modules, which require their
    # own private keys.)
    for k, v in tensors.items():
        if k.endswith(_Q_SUFFIXES) or (k.endswith(".bias") and k[: -len(".bias")] in qnames):
            continue
        mod_name, attr = k.rsplit(".", 1) if "." in k else ("", k)
        mod = enc.get_submodule(mod_name)
        if attr in mod._parameters:
            mod._parameters[attr] = nn.Parameter(v, requires_grad=False)
        elif attr in mod._buffers:
            mod._buffers[attr] = v
        else:
            raise RuntimeError(f"unexpected tensor in quantized checkpoint: {k}")

    # Non-persistent buffers are not saved; recreate them on CPU.
    emb = enc.embeddings
    if hasattr(emb, "position_ids"):
        emb.register_buffer("position_ids", torch.arange(cfg.max_position_embeddings).expand((1, -1)), persistent=False)
    if hasattr(emb, "token_type_ids"):
        emb.register_buffer("token_type_ids", torch.zeros((1, cfg.max_position_embeddings), dtype=torch.long),
                            persistent=False)
    # Anything still on `meta` was missing from the checkpoint.
    still_meta = [n for n, t in list(enc.named_parameters()) + list(enc.named_buffers()) if t.is_meta]
    if still_meta:
        raise RuntimeError(f"tensors left on meta device: {still_meta[:5]}")
    return enc.eval()
