# Architecture

## Model (Phase 3; LoRA is added in Phase 4)

```text
text ──► XLM-R tokenizer (SentencePiece, 250k vocab, truncate at 96 tokens,
         │                 pad each batch only to its longest text)
         ▼
   Shared XLM-RoBERTa-base encoder  (12 layers, hidden 768, 278M params)
         │   Phase 3: frozen pretrained weights
         │   Phase 4: frozen weights + LoRA adapters on attention query/value
         ▼
   Mean pooling over non-padding tokens ──► pooled vector (B, 768)
         │
         ├──► Sentiment head ──► logits (B, 3) ──► softmax ──► positive / neutral / negative
         │      Dropout → Linear 768→768 → Tanh → Dropout → Linear 768→3
         │
         └──► Emotion head ───► logits (B, 7) ──► softmax ──► joy / sadness / anger / fear /
                Dropout → Linear 768→768 → Tanh → Dropout → Linear 768→7      surprise / stress / neutral
```

Code: [`training/src/model.py`](../training/src/model.py), configured by [`training/configs/baseline.yaml`](../training/configs/baseline.yaml).

### Key decisions

**One encoder, two independent heads.**

- Both tasks share every encoder parameter.
- Each head produces its own logits and probabilities.
- Sentiment is never computed from emotion, or the other way round.
- Label order is fixed in [`label_mapping.py`](../training/src/label_mapping.py), saved with every checkpoint, and checked by tests.

**Mean pooling instead of the `<s>` token.**

- The pretrained XLM-R `<s>` (first-token) vector was not trained to summarize the sentence, because XLM-R has no next-sentence objective. That makes it a poor input for a frozen encoder.
- Mean pooling works for both the frozen baseline and the LoRA-tuned model.
- It's configurable (`pooling: cls`) if we want to compare later.

**The loss tolerates missing labels.**

```text
total_loss = w_s · CE_sentiment + w_e · CE_emotion      (w_s = w_e = 1.0 by default)
```

- Each CE is averaged over the rows in the batch that **have** a label for that task. Missing labels are `-100` and are excluded.
- A batch with no labels for a task contributes exactly 0 for that task, never NaN.
- Optional per-class weights are available for class imbalance (`class_weighting`).

**Checkpoints.**

- `heads.safetensors` holds both heads. Loading refuses a file that doesn't contain both.
- `khmersense_config.json` stores the label lists, base model id and revision, pooling and head settings.
- The encoder is referenced by id and revision, not copied. Inference needs the base model, plus the LoRA adapter after Phase 4, plus both heads.

### Baselines (Phase 3)

| Name | Encoder | Heads | Purpose |
|---|---|---|---|
| `majority` | — | — | Predicts each task's most frequent training class; the no-model floor |
| `untrained_heads` | Pretrained, frozen | Random init | The spec's "before fine-tuning" baseline |
| `probe_none`, `probe_inverse_sqrt` | Pretrained, frozen | Trained on cached pooled features | Shows how much a frozen encoder alone can do, so Phase 4 can show what LoRA adds |

Results are in [`evaluation/reports/phase3_baseline/`](../evaluation/reports/phase3_baseline/).

## Application (Phases 6–7)

To be documented when the FastAPI service and the Next.js frontend are built.
