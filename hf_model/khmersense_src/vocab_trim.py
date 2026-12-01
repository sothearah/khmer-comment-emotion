"""Vocabulary trimming for a smaller inference model.

XLM-R's 250,002-token embedding table (732 MB fp32, 69% of all weights)
covers ~100 languages. KhmerSense only needs Khmer and English text, so we
keep only tokens built entirely from characters such text can contain.

Rule "khmer_ascii" keeps a token iff every character (ignoring the
SentencePiece word marker U+2581) is one of:
  Khmer script, ASCII, Latin-1, punctuation / general symbols, emoji.
Special tokens (ids 0-3) are always kept at the same ids.

Why outputs stay identical: SentencePiece builds a text's pieces only from
characters present in that (normalised) text, so a text made only of those
characters can only produce kept tokens. Text in other scripts (Thai,
Chinese, ...) produces tokens that are dropped and mapped to <unk>; the
TrimmedTokenizer counts these so callers can report them.
"""

from __future__ import annotations

import unicodedata

import numpy as np
import torch
from torch import nn

SP_SPACE = "▁"
SPECIAL_IDS = (0, 1, 2, 3)  # <s>, <pad>, </s>, <unk> in XLM-R
UNK_ID = 3
PAD_ID = 1


def _char_allowed(ch: str) -> bool:
    o = ord(ch)
    if 0x1780 <= o <= 0x17FF or 0x19E0 <= o <= 0x19FF:  # Khmer, Khmer symbols
        return True
    if o <= 0xFF:  # ASCII + Latin-1
        return True
    cat = unicodedata.category(ch)
    if cat.startswith("P") or cat in ("Sm", "Sc", "Sk", "So", "Zs"):
        return True
    if 0x2000 <= o <= 0x206F or 0x1F000 <= o <= 0x1FAFF or 0x2600 <= o <= 0x27BF or o in (0xFE0F, 0x200D):
        return True
    return False


def select_token_ids(tokenizer, rule: str = "khmer_ascii") -> np.ndarray:
    if rule != "khmer_ascii":
        raise ValueError(f"unknown rule {rule!r}")
    vocab = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
    keep = []
    for i, tok in enumerate(vocab):
        s = tok.replace(SP_SPACE, "")
        if i in SPECIAL_IDS or s == "" or all(_char_allowed(ch) for ch in s):
            keep.append(i)
    kept = np.array(sorted(keep), dtype=np.int64)
    assert tuple(kept[: len(SPECIAL_IDS)]) == SPECIAL_IDS, "special tokens must keep ids 0-3"
    return kept


def build_id_map(kept: np.ndarray, full_vocab_size: int) -> np.ndarray:
    """old id -> new id; dropped tokens -> <unk> (UNK_ID, unchanged id)."""
    m = np.full(full_vocab_size, UNK_ID, dtype=np.int32)
    m[kept] = np.arange(len(kept), dtype=np.int32)
    return m


def trim_embeddings(encoder: nn.Module, kept: np.ndarray) -> None:
    """Replace word embeddings with the kept rows (in place)."""
    old = encoder.embeddings.word_embeddings
    assert old.padding_idx == PAD_ID and encoder.config.pad_token_id == PAD_ID
    new = nn.Embedding(len(kept), old.embedding_dim, padding_idx=PAD_ID)
    with torch.no_grad():
        new.weight.copy_(old.weight[torch.from_numpy(kept)])
    encoder.embeddings.word_embeddings = new
    encoder.config.vocab_size = len(kept)


def trim_tokenizer_json(tok_json: dict, kept: np.ndarray, id_map: np.ndarray) -> dict:
    """Return a copy of a Unigram tokenizer.json whose vocabulary is only the
    kept pieces, renumbered 0..len(kept)-1 (same order as the trimmed
    embedding rows). Exact for text whose original pieces are all kept: the
    best segmentation never used a removed piece, so it is still chosen."""
    import copy

    t = copy.deepcopy(tok_json)
    model = t["model"]
    if model.get("type") != "Unigram":
        raise ValueError(f"expected a Unigram tokenizer, got {model.get('type')!r}")
    model["vocab"] = [model["vocab"][i] for i in kept.tolist()]
    model["unk_id"] = int(id_map[model["unk_id"]])

    def remap(i: int) -> int:
        if i >= len(id_map) or (id_map[i] == UNK_ID and i != UNK_ID):
            raise ValueError(f"special token id {i} was not kept")
        return int(id_map[i])

    for a in t.get("added_tokens", []):
        a["id"] = remap(a["id"])
    pp = t.get("post_processor") or {}
    procs = pp.get("processors", [pp]) if pp.get("type") == "Sequence" else [pp]
    for p in procs:
        if p.get("type") == "RobertaProcessing":
            for k in ("sep", "cls"):
                p[k] = [p[k][0], remap(p[k][1])]
        elif p.get("type") == "TemplateProcessing":
            for v in p.get("special_tokens", {}).values():
                v["ids"] = [remap(i) for i in v["ids"]]
    return t


class FastTokenizer:
    """Minimal-memory tokenizer for the app: the Rust `tokenizers` library on
    the (trimmed) tokenizer.json, returning torch tensors."""

    def __init__(self, tokenizer_json_path, max_length: int):
        from tokenizers import Tokenizer

        self.tk = Tokenizer.from_file(str(tokenizer_json_path))
        self.tk.enable_truncation(max_length=max_length)
        self.tk.enable_padding(pad_id=PAD_ID, pad_token="<pad>")
        self.unk_id = self.tk.token_to_id("<unk>")

    def __call__(self, texts: list[str], max_length: int | None = None) -> dict:
        encs = self.tk.encode_batch(texts)
        ids = torch.tensor([e.ids for e in encs], dtype=torch.long)
        mask = torch.tensor([e.attention_mask for e in encs], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": mask,
                "dropped_tokens": ((ids == self.unk_id) & (mask == 1)).sum(1)}


class TrimmedTokenizer:
    """Wraps the original fast tokenizer and remaps ids to the trimmed vocab."""

    def __init__(self, tokenizer, id_map: np.ndarray):
        self.tokenizer = tokenizer
        self.id_map = torch.from_numpy(id_map.astype(np.int64))

    def __call__(self, texts: list[str], max_length: int) -> dict:
        enc = self.tokenizer(texts, padding="longest", truncation=True, max_length=max_length, return_tensors="pt")
        ids = enc["input_ids"]
        new = self.id_map[ids]
        # Tokens that were not <unk> originally but became <unk> after trimming.
        lost = ((new == UNK_ID) & (ids != UNK_ID) & (enc["attention_mask"] == 1)).sum(1)
        return {"input_ids": new, "attention_mask": enc["attention_mask"], "dropped_tokens": lost}
