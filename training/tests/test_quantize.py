"""Int8 dynamic quantization: serialisation round-trip must be exact."""

import pytest
import torch
import torch.ao.nn.quantized.dynamic as nnqd
from safetensors.torch import load_file, save_file
from transformers import XLMRobertaConfig, XLMRobertaModel

from quantize import build_quantized_encoder, quantize_encoder, quantized_tensors


@pytest.fixture()
def tiny(tmp_path):
    torch.manual_seed(0)
    cfg = XLMRobertaConfig(vocab_size=500, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                           intermediate_size=64, max_position_embeddings=130)
    enc = XLMRobertaModel(cfg, add_pooling_layer=False).eval()
    cfg.save_pretrained(tmp_path)
    return enc, tmp_path


def inputs():
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(5, 500, (3, 12), generator=g)
    ids[:, 0] = 0
    mask = torch.ones_like(ids)
    mask[2, 8:] = 0
    ids[2, 8:] = 1
    return ids, mask


def test_all_linear_layers_quantized_and_close_to_fp32(tiny):
    enc, _ = tiny
    q = quantize_encoder(enc)
    assert not any(type(m) is torch.nn.Linear for m in q.modules())
    assert sum(isinstance(m, nnqd.Linear) for m in q.modules()) == 2 * 6  # q,k,v,attn-out,ffn-in,ffn-out per layer
    ids, mask = inputs()
    with torch.no_grad():
        a = enc(input_ids=ids, attention_mask=mask).last_hidden_state
        b = q(input_ids=ids, attention_mask=mask).last_hidden_state
    assert (a - b).abs().max() < 0.1  # quantization error, not equality


def test_safetensors_roundtrip_is_exact(tiny, tmp_path):
    enc, cfg_dir = tiny
    q = quantize_encoder(enc)
    save_file(quantized_tensors(q), tmp_path / "q.safetensors")
    rebuilt = build_quantized_encoder(cfg_dir, load_file(tmp_path / "q.safetensors"))
    ids, mask = inputs()
    with torch.no_grad():
        a = q(input_ids=ids, attention_mask=mask).last_hidden_state
        b = rebuilt(input_ids=ids, attention_mask=mask).last_hidden_state
    assert torch.equal(a, b)
    assert not any(t.is_meta for t in list(rebuilt.parameters()) + list(rebuilt.buffers()))


def test_missing_tensor_is_an_error(tiny, tmp_path):
    enc, cfg_dir = tiny
    t = quantized_tensors(quantize_encoder(enc))
    t.pop("embeddings.LayerNorm.weight")
    with pytest.raises(RuntimeError, match="missing|meta"):
        build_quantized_encoder(cfg_dir, t)
