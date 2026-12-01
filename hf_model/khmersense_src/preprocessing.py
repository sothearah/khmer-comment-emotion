"""Text normalisation, de-duplication keys and script-based language detection.

Shared by the dataset pipeline and (later) the inference service, so that
training and serving see text prepared the same way.

Normalisation is deliberately conservative (spec section 5):
  * Unicode NFC only (canonical equivalence; NOT NFKC, which can rewrite
    characters). Khmer letters, signs, Khmer punctuation (។ ៕ ៗ) and emoji
    are preserved.
  * Control characters and the BOM are removed; runs of whitespace collapse
    to one space. Zero-width characters (U+200B/C/D), which Khmer text uses
    as invisible word separators, are kept in the text.
"""

from __future__ import annotations

import re
import unicodedata

_CONTROL = re.compile(r"[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F-\u009F﻿]")
_WS = re.compile(r"\s+")
_ZERO_WIDTH = re.compile(r"[​‌‍⁠]")
_KHMER = re.compile(r"[ក-៿᧠-᧿]")
_LATIN_WORD = re.compile(r"[A-Za-z]{2,}")
# Anonymisation placeholders used by GoEmotions; not real language content.
_PLACEHOLDER = re.compile(r"\[(?:NAME|RELIGION)\]")

LANGUAGES = ("khmer", "english", "mixed", "other")


def normalize_text(text: str | None) -> str:
    """Conservatively clean one text. Returns "" for None/blank input."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = _CONTROL.sub(" ", text)
    return _WS.sub(" ", text).strip()


def dedupe_key(text: str) -> str:
    """Aggressive key for duplicate detection only (never used as model input).

    Case-folded, placeholders unified, zero-width characters, punctuation and
    whitespace differences removed.
    """
    t = normalize_text(text)
    t = _PLACEHOLDER.sub("<ph>", t).casefold()
    t = _ZERO_WIDTH.sub("", t)
    t = "".join(ch for ch in t if not unicodedata.category(ch).startswith("P"))
    return _WS.sub(" ", t).strip()


def has_content(text: str) -> bool:
    """True if the text has at least one letter (any script) or symbol such as
    an emoji once anonymisation placeholders are removed. Rows like
    "[NAME]. [NAME]." or ":((" carry no analysable content."""
    t = _PLACEHOLDER.sub(" ", text)
    return any(unicodedata.category(ch)[0] == "L" or unicodedata.category(ch) == "So" for ch in t)


def detect_language(text: str) -> str:
    """Script-based language category: khmer / english / mixed / other.

    * khmer   - contains Khmer script and no Latin word of 2+ letters
    * english - Latin words and no Khmer script
    * mixed   - both Khmer script and at least one Latin word
    * other   - neither (e.g. only emoji, digits, punctuation)

    Limitations (documented in docs/dataset.md): Latin-script text is assumed
    to be English, so romanised Khmer ("khnhom sabay") is labelled english;
    a single English loanword inside Khmer text makes it "mixed".
    """
    t = _PLACEHOLDER.sub(" ", text)
    has_khmer = bool(_KHMER.search(t))
    has_latin = bool(_LATIN_WORD.search(t))
    if has_khmer and has_latin:
        return "mixed"
    if has_khmer:
        return "khmer"
    if has_latin:
        return "english"
    return "other"
