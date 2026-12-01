"""Model tests on a tiny random XLM-R (fast, no 1 GB download needed)."""

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, XLMRobertaConfig, XLMRobertaModel

from data_loader import IGNORE_INDEX, Collator, MultiTaskDataset, label_ids
from label_mapping import EMOTION2ID, EMOTION_LABELS, SENTIMENT2ID, SENTIMENT_LABELS
from metrics import task_metrics
from model import MultiTaskConfig, MultiTaskModel, count_parameters, masked_cross_entropy, pool

BASE = "FacebookAI/xlm-roberta-base"


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    except OSError:
        pytest.skip("XLM-R tokenizer not in local cache")


@pytest.fixture()
def model():
    torch.manual_seed(0)
    enc = XLMRobertaModel(
        XLMRobertaConfig(vocab_size=250002, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                         intermediate_size=64, max_position_embeddings=130),
        add_pooling_layer=False,
    )
    m = MultiTaskModel(enc, MultiTaskConfig())
    m.eval()
    return m


TEXTS = ["ខ្ញុំសប្បាយចិត្តណាស់", "I am very disappointed", "ថ្ងៃនេះ so amazing", "Meeting នេះ boring ណាស់"]


def batch(tokenizer, texts=TEXTS):
    return tokenizer(texts, padding="longest", truncation=True, max_length=96, return_tensors="pt")


# ------------------------------------------------------------------ shapes
def test_forward_shapes_and_probabilities(model, tokenizer):
    enc = batch(tokenizer)
    with torch.no_grad():
        out = model(**enc)
    assert out["sentiment_logits"].shape == (4, 3)
    assert out["emotion_logits"].shape == (4, 7)
    for k in ("sentiment_logits", "emotion_logits"):
        p = out[k].softmax(-1)
        assert torch.allclose(p.sum(-1), torch.ones(4), atol=1e-6)


def test_head_label_order_matches_label_mapping(model):
    assert model.cfg.sentiment_labels == SENTIMENT_LABELS
    assert model.cfg.emotion_labels == EMOTION_LABELS
    assert [SENTIMENT2ID[l] for l in SENTIMENT_LABELS] == [0, 1, 2]
    assert [EMOTION2ID[l] for l in EMOTION_LABELS] == list(range(7))


def test_mean_pooling_ignores_padding(model, tokenizer):
    with torch.no_grad():
        alone = model.encode(**batch(tokenizer, [TEXTS[0]]))
        padded = model.encode(**batch(tokenizer, [TEXTS[0], "a much longer english sentence " * 5]))
    assert torch.allclose(alone[0], padded[0], atol=1e-5)


def test_pool_modes():
    h = torch.arange(24, dtype=torch.float).reshape(1, 4, 6)
    m = torch.tensor([[1, 1, 0, 0]])
    assert torch.equal(pool(h, m, "cls"), h[:, 0])
    assert torch.allclose(pool(h, m, "mean"), h[:, :2].mean(1))


# -------------------------------------------------------------------- loss
def test_masked_loss_matches_manual_ce_on_labelled_rows():
    torch.manual_seed(0)
    logits = torch.randn(5, 7)
    labels = torch.tensor([0, IGNORE_INDEX, 3, IGNORE_INDEX, 6])
    loss, n = masked_cross_entropy(logits, labels)
    keep = labels != IGNORE_INDEX
    assert n == 3
    assert torch.allclose(loss, F.cross_entropy(logits[keep], labels[keep]))


def test_task_with_no_labels_contributes_zero_not_nan(model, tokenizer):
    model.train()
    enc = batch(tokenizer)
    s = torch.tensor([0, 2, 0, 2])
    e = torch.full((4,), IGNORE_INDEX)
    out = model(**enc, sentiment_labels=s, emotion_labels=e)
    assert out["n_emotion"] == 0 and out["emotion_loss"].item() == 0.0
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_loss_weights_are_applied(model, tokenizer):
    enc = batch(tokenizer)
    s, e = torch.tensor([0, 2, 0, 1]), torch.tensor([0, 1, 4, 6])
    with torch.no_grad():
        out = model(**enc, sentiment_labels=s, emotion_labels=e)
        model.cfg.sentiment_weight, model.cfg.emotion_weight = 0.3, 2.0
        out2 = model(**enc, sentiment_labels=s, emotion_labels=e)
    expected = 0.3 * out["sentiment_loss"] + 2.0 * out["emotion_loss"]
    assert torch.allclose(out2["loss"], expected, atol=1e-6)


def test_frozen_encoder_only_heads_get_gradients(model, tokenizer):
    model.freeze_encoder()
    model.train()
    out = model(**batch(tokenizer), sentiment_labels=torch.tensor([0, 1, 2, 0]),
                emotion_labels=torch.tensor([0, 1, 2, 3]))
    out["loss"].backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    for head in (model.sentiment_head, model.emotion_head):
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters())
    c = count_parameters(model)
    head_params = sum(p.numel() for p in model.sentiment_head.parameters()) + sum(
        p.numel() for p in model.emotion_head.parameters())
    assert c["trainable"] == head_params


# ------------------------------------------------------------ save / load
def test_save_and_reload_heads_gives_identical_logits(model, tokenizer, tmp_path):
    enc = batch(tokenizer)
    with torch.no_grad():
        before = model(**enc)
    model.save_heads(tmp_path, {"note": "test"})
    torch.manual_seed(123)
    fresh = MultiTaskModel(model.encoder, MultiTaskConfig.from_json(tmp_path / "khmersense_config.json")).eval()
    with torch.no_grad():
        assert not torch.allclose(fresh(**enc)["sentiment_logits"], before["sentiment_logits"])
        fresh.load_heads(tmp_path)
        after = fresh(**enc)
    assert torch.equal(after["sentiment_logits"], before["sentiment_logits"])
    assert torch.equal(after["emotion_logits"], before["emotion_logits"])


def test_load_refuses_checkpoint_missing_a_head(model, tmp_path):
    from safetensors.torch import save_file
    sd = {k: v for k, v in model.head_state_dict().items() if k.startswith("sentiment_head.")}
    save_file(sd, tmp_path / "heads.safetensors")
    with pytest.raises(ValueError, match="BOTH heads"):
        model.load_heads(tmp_path)


# ------------------------------------------------------------------- data
def test_label_ids_missing_and_unknown():
    ids = label_ids(pd.Series(["joy", None, np.nan, "stress"]), EMOTION2ID)
    assert ids.tolist() == [EMOTION2ID["joy"], IGNORE_INDEX, IGNORE_INDEX, EMOTION2ID["stress"]]
    with pytest.raises(ValueError, match="unknown label"):
        label_ids(pd.Series(["happy"]), EMOTION2ID)


def test_collator_batches(tokenizer):
    df = pd.DataFrame({"text": TEXTS, "sentiment": ["positive", None, "positive", "negative"],
                       "emotion": ["joy", "sadness", None, "stress"]})
    b = Collator(tokenizer, 96)([MultiTaskDataset(df)[i] for i in range(4)])
    assert b["input_ids"].shape == b["attention_mask"].shape and b["input_ids"].shape[0] == 4
    assert b["sentiment_labels"].tolist() == [0, IGNORE_INDEX, 0, 2]
    assert b["emotion_labels"].tolist() == [0, 1, IGNORE_INDEX, 5]


# ---------------------------------------------------------------- metrics
def test_metrics_macro_over_supported_classes_only():
    yt = np.array([0, 0, 1, 1, IGNORE_INDEX])
    yp = np.array([0, 1, 1, 1, 6])
    m = task_metrics(yt, yp, EMOTION_LABELS)
    assert m["n"] == 4
    assert m["macro_over_classes"] == ["joy", "sadness"]
    assert "stress" in m["classes_without_support"]
    assert m["accuracy"] == pytest.approx(0.75)
    assert np.array(m["confusion_matrix"]["rows_true_cols_pred"]).shape == (7, 7)
    assert m["per_class"]["neutral"]["predicted"] == 0  # the ignored row's prediction is not counted
