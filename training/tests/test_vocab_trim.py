"""Vocabulary trimming must not change outputs for Khmer/English/mixed text."""

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer, XLMRobertaConfig, XLMRobertaModel

from vocab_trim import PAD_ID, UNK_ID, TrimmedTokenizer, build_id_map, select_token_ids, trim_embeddings


@pytest.fixture(scope="module")
def tok():
    try:
        return AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base", local_files_only=True)
    except OSError:
        pytest.skip("XLM-R tokenizer not in local cache")


@pytest.fixture(scope="module")
def kept(tok):
    return select_token_ids(tok)


def test_special_ids_kept_in_place_and_rule_size(tok, kept):
    assert kept[:4].tolist() == [0, 1, 2, 3]
    assert 90_000 < len(kept) < 120_000  # measured 102,204 for khmer_ascii
    m = build_id_map(kept, len(tok))
    assert m[PAD_ID] == PAD_ID and m[UNK_ID] == UNK_ID


@pytest.mark.parametrize("text", [
    "ខ្ញុំសប្បាយចិត្តណាស់", "ថ្ងៃនេះ so amazing", "Wow ម្ហូបនេះឆ្ងាញ់ណាស់ 😋",
    "I'm worried about tomorrow!!", "café — “quotes” 50% off 🔥", "ខ្ញុំ​សប្បាយ។",
])
def test_khmer_english_text_loses_no_tokens(tok, kept, text):
    ttok = TrimmedTokenizer(tok, build_id_map(kept, len(tok)))
    enc = ttok([text], 96)
    assert enc["dropped_tokens"].item() == 0
    # Remapped ids point back to the same original tokens.
    orig = tok([text], return_tensors="pt")["input_ids"][0]
    assert torch.equal(torch.from_numpy(kept)[enc["input_ids"][0]], orig)


def test_other_scripts_are_counted_as_dropped(tok, kept):
    ttok = TrimmedTokenizer(tok, build_id_map(kept, len(tok)))
    assert ttok(["你好世界"], 96)["dropped_tokens"].item() > 0


def test_trimmed_tokenizer_json_reproduces_remapped_ids(tok, kept, tmp_path):
    import json

    from vocab_trim import FastTokenizer, trim_tokenizer_json

    tok.save_pretrained(tmp_path)
    tj = json.loads((tmp_path / "tokenizer.json").read_text(encoding="utf-8"))
    id_map = build_id_map(kept, len(tok))
    trimmed = trim_tokenizer_json(tj, kept, id_map)
    assert len(trimmed["model"]["vocab"]) == len(kept)
    (tmp_path / "trimmed.json").write_text(json.dumps(trimmed, ensure_ascii=False), encoding="utf-8")
    fast = FastTokenizer(tmp_path / "trimmed.json", 96)
    texts = ["ខ្ញុំសប្បាយចិត្តណាស់", "Meeting នេះ boring ណាស់", "Wow ម្ហូបនេះឆ្ងាញ់ណាស់ 😋",
             "I'm worried about tomorrow!!", "ok"]
    ref = TrimmedTokenizer(tok, id_map)(texts, 96)
    got = fast(texts)
    assert torch.equal(got["input_ids"], ref["input_ids"])
    assert torch.equal(got["attention_mask"], ref["attention_mask"])
    assert fast(["你好世界"])["dropped_tokens"].item() > 0


def test_trimmed_encoder_gives_identical_outputs(tok, kept):
    torch.manual_seed(0)
    enc = XLMRobertaModel(XLMRobertaConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=2,
                                           num_attention_heads=2, intermediate_size=64,
                                           max_position_embeddings=130), add_pooling_layer=False).eval()
    texts = ["ខ្ញុំសប្បាយចិត្តណាស់", "Meeting នេះ boring ណាស់", "I am very disappointed"]
    full = tok(texts, padding="longest", return_tensors="pt")
    with torch.no_grad():
        ref = enc(**full).last_hidden_state
        trim_embeddings(enc, kept)
        t = TrimmedTokenizer(tok, build_id_map(kept, len(tok)))(texts, 96)
        got = enc(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).last_hidden_state
    assert enc.config.vocab_size == len(kept)
    assert torch.allclose(ref, got, atol=1e-6)
