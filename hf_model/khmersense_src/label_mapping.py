"""Target label sets and source-to-target label mappings.

Every mapping here is an explicit, reviewable decision (see docs/dataset.md).
Source labels outside the target taxonomy are NOT forced into it: the
example simply has no label for that task (stored as None) and the reason
is recorded.
"""

from __future__ import annotations

# Label id for "no label for this task" (excluded from that task's loss/metrics).
IGNORE_INDEX = -100

SENTIMENT_LABELS: list[str] = ["positive", "neutral", "negative"]
EMOTION_LABELS: list[str] = ["joy", "sadness", "anger", "fear", "surprise", "stress", "neutral"]
SENTIMENT2ID = {l: i for i, l in enumerate(SENTIMENT_LABELS)}
EMOTION2ID = {l: i for i, l in enumerate(EMOTION_LABELS)}

# Label provenance values stored alongside each label.
SRC_HUMAN = "human"  # assigned by human annotators in the source dataset
SRC_WEAK_GOEMO = "weak_from_goemotions_emotion"  # derived by rule, NOT human sentiment
SRC_GOLD = "gold_handlabelled"  # project's own hand-labelled data

# --------------------------------------------------------------------- GoEmotions
GOEMOTIONS_NAMES: list[str] = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion",
    "curiosity", "desire", "disappointment", "disapproval", "disgust", "embarrassment",
    "excitement", "fear", "gratitude", "grief", "joy", "love", "nervousness", "optimism",
    "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral",
]

# Emotion: same-name correspondences only. Notably NOT mapped:
#   nervousness -> stress (rater agreement only 13%, and a different concept),
#   grief -> sadness, annoyance -> anger, love/amusement/excitement -> joy.
GOEMOTIONS_TO_EMOTION: dict[str, str] = {
    "joy": "joy",
    "sadness": "sadness",
    "anger": "anger",
    "fear": "fear",
    "surprise": "surprise",
    "neutral": "neutral",
}

# Sentiment polarity grouping published with GoEmotions (Demszky et al., 2020,
# "GoEmotions: A Dataset of Fine-Grained Emotions", Sec. 3 sentiment grouping).
# Used ONLY to create WEAK sentiment labels (user decision, 2026-11-30).
GOEMOTIONS_POLARITY: dict[str, str] = {
    **{e: "positive" for e in (
        "admiration", "amusement", "approval", "caring", "desire", "excitement",
        "gratitude", "joy", "love", "optimism", "pride", "relief")},
    **{e: "negative" for e in (
        "anger", "annoyance", "disappointment", "disapproval", "disgust", "embarrassment",
        "fear", "grief", "nervousness", "remorse", "sadness")},
    **{e: "ambiguous" for e in ("confusion", "curiosity", "realization", "surprise")},
    "neutral": "neutral",
}
assert set(GOEMOTIONS_POLARITY) == set(GOEMOTIONS_NAMES)


def map_goemotions(label_ids: list[int]) -> dict:
    """Map one GoEmotions (simplified) example to target labels.

    Emotion: only single-label examples whose label is in the target
    taxonomy; everything else gets no emotion label.
    Weak sentiment: from the polarity grouping. Ambiguous emotions
    (e.g. surprise) contribute nothing; if the remaining polarities disagree,
    or neutral co-occurs with an emotion, no sentiment label is assigned.
    """
    names = [GOEMOTIONS_NAMES[i] for i in label_ids]

    if len(names) == 1 and names[0] in GOEMOTIONS_TO_EMOTION:
        emotion, emotion_reason = GOEMOTIONS_TO_EMOTION[names[0]], "mapped"
    elif len(names) == 1:
        emotion, emotion_reason = None, f"unsupported:{names[0]}"
    else:
        emotion, emotion_reason = None, "multi_label"

    pols = {GOEMOTIONS_POLARITY[n] for n in names}
    if pols == {"neutral"}:
        sentiment, sentiment_reason = "neutral", "mapped"
    elif "neutral" in pols:
        sentiment, sentiment_reason = None, "neutral_with_emotion"
    else:
        definite = pols - {"ambiguous"}
        if not definite:
            sentiment, sentiment_reason = None, "ambiguous_only"
        elif len(definite) == 1:
            sentiment, sentiment_reason = definite.pop(), "mapped"
        else:
            sentiment, sentiment_reason = None, "mixed_polarity"

    return {
        "source_labels": names,
        "emotion": emotion,
        "emotion_reason": emotion_reason,
        "sentiment": sentiment,
        "sentiment_reason": sentiment_reason,
    }


# ------------------------------------------------------------ Khmer (pending)
# Proposed mapping for phonsobon/Text_Emotional_kh. NOT applied until the
# data has been inspected (access is gated); review against real examples.
KHMER_TEXT_EMOTIONAL_TO_EMOTION_PROPOSED: dict[str, str] = {
    "happy": "joy",
    "sad": "sadness",
    "angry": "anger",
    "fear": "fear",
    "surprise": "surprise",
    "stress": "stress",
    "neutral": "neutral",
}
