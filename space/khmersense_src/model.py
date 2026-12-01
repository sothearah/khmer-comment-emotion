"""Multi-task classifier: one shared XLM-RoBERTa encoder, two classification heads.

    text -> tokenizer -> shared encoder -> pooled representation (768)
                                             |-> sentiment head -> 3 logits
                                             '-> emotion head   -> 7 logits

The two tasks share every encoder parameter but have independent heads,
independent logits/probabilities and independent cross-entropy losses:

    total_loss = w_s * CE(sentiment) + w_e * CE(emotion)

Rows without a label for a task carry IGNORE_INDEX and are excluded from
that task's loss (mean over labelled rows only). A batch with no labels for
a task contributes exactly 0 for that task (never NaN).

Phase 4 wraps `self.encoder` with LoRA; this module stays unchanged.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

from label_mapping import EMOTION_LABELS, IGNORE_INDEX, SENTIMENT_LABELS

HEADS_FILE = "heads.safetensors"
CONFIG_FILE = "khmersense_config.json"


@dataclass
class MultiTaskConfig:
    base_model: str = "FacebookAI/xlm-roberta-base"
    base_revision: str | None = None
    pooling: str = "mean"  # mean | cls
    head_type: str = "mlp"  # mlp | linear
    head_dropout: float = 0.1
    max_length: int = 96
    sentiment_weight: float = 1.0
    emotion_weight: float = 1.0
    sentiment_labels: list[str] = field(default_factory=lambda: list(SENTIMENT_LABELS))
    emotion_labels: list[str] = field(default_factory=lambda: list(EMOTION_LABELS))

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> "MultiTaskConfig":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


class ClassificationHead(nn.Module):
    def __init__(self, hidden: int, num_labels: int, kind: str, dropout: float):
        super().__init__()
        if kind == "mlp":
            self.net = nn.Sequential(
                nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.Tanh(),
                nn.Dropout(dropout), nn.Linear(hidden, num_labels),
            )
        elif kind == "linear":
            self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_labels))
        else:
            raise ValueError(f"unknown head_type {kind!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def pool(hidden: torch.Tensor, attention_mask: torch.Tensor, mode: str) -> torch.Tensor:
    """(B, T, H) -> (B, H). 'mean' averages non-padding tokens only."""
    if mode == "cls":
        return hidden[:, 0]
    if mode == "mean":
        m = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)
    raise ValueError(f"unknown pooling {mode!r}")


def masked_cross_entropy(
    logits: torch.Tensor, labels: torch.Tensor, weight: torch.Tensor | None = None
) -> tuple[torch.Tensor, int]:
    """Mean CE over rows whose label != IGNORE_INDEX. Returns (loss, n_labelled).
    With no labelled rows returns a zero that still participates in autograd."""
    valid = labels != IGNORE_INDEX
    n = int(valid.sum())
    if n == 0:
        return logits.sum() * 0.0, 0
    return F.cross_entropy(logits[valid], labels[valid], weight=weight), n


class MultiTaskModel(nn.Module):
    def __init__(self, encoder: nn.Module, cfg: MultiTaskConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.sentiment_head = ClassificationHead(hidden, len(cfg.sentiment_labels), cfg.head_type, cfg.head_dropout)
        self.emotion_head = ClassificationHead(hidden, len(cfg.emotion_labels), cfg.head_type, cfg.head_dropout)
        # Optional per-class loss weights (set via set_class_weights).
        self.register_buffer("sentiment_class_weight", None, persistent=False)
        self.register_buffer("emotion_class_weight", None, persistent=False)

    # ------------------------------------------------------------ construction
    @classmethod
    def from_pretrained(cls, cfg: MultiTaskConfig, local_files_only: bool = True) -> "MultiTaskModel":
        from transformers import AutoModel

        encoder = AutoModel.from_pretrained(
            cfg.base_model, revision=cfg.base_revision, local_files_only=local_files_only,
            add_pooling_layer=False,  # the model pools itself (see `pool`)
        )
        return cls(encoder, cfg)

    def set_class_weights(self, sentiment: torch.Tensor | None, emotion: torch.Tensor | None) -> None:
        self.sentiment_class_weight = sentiment
        self.emotion_class_weight = emotion

    def freeze_encoder(self) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = False

    # ------------------------------------------------------------------ forward
    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return pool(out.last_hidden_state, attention_mask, self.cfg.pooling)

    def heads(self, pooled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.sentiment_head(pooled), self.emotion_head(pooled)

    def compute_loss(self, s_logits, e_logits, s_labels, e_labels) -> dict:
        ls, ns = masked_cross_entropy(s_logits, s_labels, self.sentiment_class_weight)
        le, ne = masked_cross_entropy(e_logits, e_labels, self.emotion_class_weight)
        total = self.cfg.sentiment_weight * ls + self.cfg.emotion_weight * le
        return {"loss": total, "sentiment_loss": ls, "emotion_loss": le, "n_sentiment": ns, "n_emotion": ne}

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        sentiment_labels: torch.Tensor | None = None,
        emotion_labels: torch.Tensor | None = None,
        **_: object,
    ) -> dict:
        s_logits, e_logits = self.heads(self.encode(input_ids, attention_mask))
        out = {"sentiment_logits": s_logits, "emotion_logits": e_logits}
        if sentiment_labels is not None and emotion_labels is not None:
            out.update(self.compute_loss(s_logits, e_logits, sentiment_labels, emotion_labels))
        return out

    # ---------------------------------------------------------- save / restore
    def head_state_dict(self) -> dict[str, torch.Tensor]:
        sd = {f"sentiment_head.{k}": v for k, v in self.sentiment_head.state_dict().items()}
        sd.update({f"emotion_head.{k}": v for k, v in self.emotion_head.state_dict().items()})
        return {k: v.detach().cpu().contiguous() for k, v in sd.items()}

    def save_heads(self, out_dir: str | Path, extra_metadata: dict | None = None) -> None:
        """Save both heads + config. The encoder is referenced by id/revision
        (unchanged pretrained weights in the baseline; LoRA adapter in Phase 4)."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        save_file(self.head_state_dict(), out / HEADS_FILE,
                  metadata={k: str(v) for k, v in (extra_metadata or {}).items()})
        self.cfg.to_json(out / CONFIG_FILE)

    def load_heads(self, in_dir: str | Path) -> None:
        sd = load_file(Path(in_dir) / HEADS_FILE)
        s = {k.split(".", 1)[1]: v for k, v in sd.items() if k.startswith("sentiment_head.")}
        e = {k.split(".", 1)[1]: v for k, v in sd.items() if k.startswith("emotion_head.")}
        if not s or not e:
            raise ValueError(f"{in_dir}: checkpoint must contain BOTH heads (found {len(s)} / {len(e)} tensors)")
        self.sentiment_head.load_state_dict(s, strict=True)
        self.emotion_head.load_state_dict(e, strict=True)


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "trainable_pct": round(100 * trainable / total, 4)}
