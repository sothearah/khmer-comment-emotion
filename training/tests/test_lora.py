"""LoRA tests on a tiny random XLM-R."""

import pandas as pd
import pytest
import torch
from transformers import AutoTokenizer, XLMRobertaConfig, XLMRobertaModel

from data_loader import sample_train
from lora import (
    apply_lora,
    load_checkpoint,
    restore_trainable_state,
    save_checkpoint,
    trainable_state,
)
from model import MultiTaskConfig, MultiTaskModel

TEXTS = ["ខ្ញុំសប្បាយចិត្តណាស់", "I am very disappointed", "ថ្ងៃនេះ so amazing", "Meeting នេះ boring ណាស់"]
LORA = dict(r=8, alpha=16, dropout=0.1, target_modules=["query", "value"])


def tiny_encoder(seed=0):
    torch.manual_seed(seed)
    return XLMRobertaModel(
        XLMRobertaConfig(vocab_size=250002, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                         intermediate_size=64, max_position_embeddings=130),
        add_pooling_layer=False,
    )


@pytest.fixture(scope="module")
def enc():
    try:
        tok = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base", local_files_only=True)
    except OSError:
        pytest.skip("XLM-R tokenizer not in local cache")
    return tok(TEXTS, padding="longest", return_tensors="pt")


def test_lora_is_noop_at_init_and_wraps_query_value(enc):
    m = MultiTaskModel(tiny_encoder(), MultiTaskConfig()).eval()
    with torch.no_grad():
        before = m(**enc)
    report = apply_lora(m, **LORA)
    m.eval()
    with torch.no_grad():
        after = m(**enc)
    assert torch.allclose(before["emotion_logits"], after["emotion_logits"], atol=1e-6)  # B starts at 0
    assert report["lora_wrapped_modules"] == 4  # 2 layers x (query, value)
    assert report["encoder_base_frozen"]
    assert set(report["trainable_by_group"]) == {"sentiment_head", "emotion_head", "lora_query", "lora_value"}
    # r * (in + out) per wrapped module, hidden 32
    assert report["trainable_by_group"]["lora_query"] == 2 * 8 * (32 + 32)


def test_unknown_target_module_is_rejected():
    m = MultiTaskModel(tiny_encoder(), MultiTaskConfig())
    with pytest.raises(ValueError, match="not found"):
        apply_lora(m, r=8, alpha=16, dropout=0.1, target_modules=["q_proj"])


def test_training_step_updates_only_lora_and_heads(enc):
    m = MultiTaskModel(tiny_encoder(), MultiTaskConfig())
    apply_lora(m, **LORA)
    frozen_before = {n: p.detach().clone() for n, p in m.named_parameters() if not p.requires_grad}
    train_before = trainable_state(m)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    m.train()
    out = m(**enc, sentiment_labels=torch.tensor([0, 2, 0, 2]), emotion_labels=torch.tensor([0, 1, 0, 2]))
    out["loss"].backward()
    opt.step()
    for n, p in m.named_parameters():
        if not p.requires_grad:
            assert torch.equal(p, frozen_before[n]), f"frozen param changed: {n}"
    changed = [n for n, p in m.named_parameters() if p.requires_grad and not torch.equal(p, train_before[n])]
    assert any("lora_B" in n for n in changed)
    assert any(n.startswith("sentiment_head.") for n in changed)
    assert any(n.startswith("emotion_head.") for n in changed)


def test_snapshot_restore_roundtrip(enc):
    m = MultiTaskModel(tiny_encoder(), MultiTaskConfig())
    apply_lora(m, **LORA)
    snap = trainable_state(m)
    with torch.no_grad():
        for p in m.parameters():
            if p.requires_grad:
                p.add_(1.0)
    restore_trainable_state(m, snap)
    assert all(torch.equal(p, snap[n]) for n, p in m.named_parameters() if p.requires_grad)


def test_save_and_reload_checkpoint_reproduces_predictions(enc, tmp_path):
    m = MultiTaskModel(tiny_encoder(), MultiTaskConfig())
    apply_lora(m, **LORA)
    with torch.no_grad():  # make LoRA non-trivial so the adapter actually matters
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.5)
    m.eval()
    with torch.no_grad():
        ref = m(**enc)
    info = save_checkpoint(m, tmp_path, {"test": True})
    assert "adapter/adapter_model.safetensors" in info["files"] and "heads.safetensors" in info["files"]
    reloaded = load_checkpoint(tmp_path, encoder=tiny_encoder())  # fresh base weights, same seed
    with torch.no_grad():
        out = reloaded(**enc)
    assert torch.allclose(out["sentiment_logits"], ref["sentiment_logits"], atol=1e-6)
    assert torch.allclose(out["emotion_logits"], ref["emotion_logits"], atol=1e-6)
    # Without the adapter, predictions differ -> the adapter was really loaded.
    plain = MultiTaskModel(tiny_encoder(), MultiTaskConfig()).eval()
    plain.load_heads(tmp_path)
    with torch.no_grad():
        assert not torch.allclose(plain(**enc)["emotion_logits"], ref["emotion_logits"], atol=1e-4)


def test_sample_train_modes():
    df = pd.DataFrame({
        "uid": range(1000),
        "emotion": (["neutral"] * 500 + ["joy"] * 100 + ["fear"] * 20 + [None] * 380),
        "sentiment": (["neutral"] * 500 + ["positive"] * 100 + ["negative"] * 20 + ["positive"] * 200 + ["negative"] * 180),
    })
    b = sample_train(df, 200, "balanced_emotion", 0)
    counts = b["emotion"].value_counts()
    assert counts["fear"] == 20 and counts["joy"] == 33 and counts["neutral"] == 33  # 100 // 3 per class, capped
    assert b["uid"].is_unique and abs(len(b) - 200) <= 5
    # Natural-sentiment variant: emotion half balanced, sentiment topped up to natural shares
    # (natural: neutral 50%, positive 30%, negative 20%).
    v = sample_train(df, 200, "balanced_emotion_natural_sentiment", 0)
    assert v["uid"].is_unique
    vs = v["sentiment"].value_counts(normalize=True)
    assert abs(vs["neutral"] - 0.5) < 0.05 and abs(vs["positive"] - 0.3) < 0.05
    assert v["emotion"].value_counts()["fear"] == 20  # all available fear rows kept
    s = sample_train(df, 100, "stratified", 0)
    assert abs(len(s) - 100) <= 5
    assert len(sample_train(df, None, "stratified", 0)) == 1000
