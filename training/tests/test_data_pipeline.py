import unicodedata

import pytest

from label_mapping import (
    EMOTION2ID,
    EMOTION_LABELS,
    GOEMOTIONS_NAMES,
    SENTIMENT2ID,
    SENTIMENT_LABELS,
    map_goemotions,
)
from preprocessing import dedupe_key, detect_language, has_content, normalize_text

GE = {n: i for i, n in enumerate(GOEMOTIONS_NAMES)}


# ------------------------------------------------------------ normalisation
def test_normalize_preserves_khmer_text_exactly():
    s = "ខ្ញុំបារម្ភអំពីការប្រឡងថ្ងៃស្អែក។"
    assert normalize_text(s) == unicodedata.normalize("NFC", s)
    assert normalize_text(s) == s


def test_normalize_keeps_emoji_punctuation_and_zero_width_space():
    s = "Wow ម្ហូប​នេះ ឆ្ងាញ់ណាស់!! 😋"
    out = normalize_text(s)
    assert "😋" in out and "!!" in out and "​" in out


def test_normalize_collapses_whitespace_and_removes_controls():
    assert normalize_text("  hello\t\n  world\u0007 ﻿") == "hello world"
    assert normalize_text(None) == ""
    assert normalize_text("   ") == ""


def test_normalize_is_nfc_not_nfkc():
    # NFKC would turn the ligature "ﬁ" into "fi"; NFC must not.
    assert normalize_text("ﬁne") == "ﬁne"


def test_dedupe_key_ignores_case_punctuation_zero_width_and_placeholders():
    assert dedupe_key("Thank you!!") == dedupe_key("thank you")
    assert dedupe_key("ខ្ញុំ​សប្បាយ។") == dedupe_key("ខ្ញុំសប្បាយ")
    assert dedupe_key("[NAME] is great") == dedupe_key("[RELIGION] is great")
    assert dedupe_key("I love this") != dedupe_key("I hate this")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("ខ្ញុំសប្បាយចិត្តណាស់", "khmer"),
        ("I am very disappointed", "english"),
        ("ថ្ងៃនេះ so amazing", "mixed"),
        ("Meeting នេះ boring ណាស់", "mixed"),
        ("ខ្ញុំសប្បាយ 😋", "khmer"),
        ("[NAME] ខ្ញុំសប្បាយ", "khmer"),  # placeholder is not Latin content
        ("😋😋", "other"),
        ("123 !!", "other"),
    ],
)
def test_detect_language(text, expected):
    assert detect_language(text) == expected


def test_has_content():
    assert has_content("ok")
    assert has_content("ខ្ញុំ")
    assert has_content("😋")
    assert not has_content("[NAME]. [NAME].")
    assert not has_content(":((")


# ------------------------------------------------------------ label mapping
def test_label_sets_match_spec():
    assert SENTIMENT_LABELS == ["positive", "neutral", "negative"]
    assert set(EMOTION_LABELS) == {"joy", "sadness", "anger", "fear", "surprise", "stress", "neutral"}
    assert len(EMOTION_LABELS) == 7
    assert sorted(SENTIMENT2ID.values()) == list(range(3))
    assert sorted(EMOTION2ID.values()) == list(range(7))


def test_goemotions_single_supported_label():
    r = map_goemotions([GE["joy"]])
    assert (r["emotion"], r["sentiment"]) == ("joy", "positive")
    r = map_goemotions([GE["neutral"]])
    assert (r["emotion"], r["sentiment"]) == ("neutral", "neutral")


def test_goemotions_unsupported_labels_are_not_forced():
    for name in ("love", "nervousness", "grief", "annoyance", "admiration"):
        r = map_goemotions([GE[name]])
        assert r["emotion"] is None
        assert r["emotion_reason"] == f"unsupported:{name}"


def test_goemotions_multilabel_gets_no_emotion():
    r = map_goemotions([GE["joy"], GE["love"]])
    assert r["emotion"] is None and r["emotion_reason"] == "multi_label"
    assert r["sentiment"] == "positive"


def test_surprise_does_not_determine_sentiment():
    r = map_goemotions([GE["surprise"]])
    assert r["emotion"] == "surprise"
    assert r["sentiment"] is None and r["sentiment_reason"] == "ambiguous_only"


def test_mixed_polarity_and_neutral_with_emotion_get_no_sentiment():
    assert map_goemotions([GE["joy"], GE["sadness"]])["sentiment"] is None
    assert map_goemotions([GE["anger"], GE["neutral"]])["sentiment"] is None


def test_ambiguous_label_is_ignored_when_polarity_is_clear():
    r = map_goemotions([GE["surprise"], GE["fear"]])
    assert r["sentiment"] == "negative" and r["emotion"] is None
