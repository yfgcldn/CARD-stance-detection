"""Textual complexity scoring.

This module reproduces the formula and preprocessing used for the CARD
complexity score. The implemented grouping threshold is fixed at
``0.536476212``; values equal to the threshold are assigned to ``low``.
"""

from __future__ import annotations

import math
import re
from typing import Any

# Implemented global cutoff used for the complexity groups in the paper.
COMPLEXITY_THRESHOLD = 0.536476212


def average_sentence_length(text: str) -> float:
    sentences = re.split(r"[.?!]+", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return 0.0
    lengths = [len(s.split()) for s in sentences]
    return sum(lengths) / len(lengths)


def normalize_sentence_length_saturate(
    length: float, l50: float = 15, steepness: float = 0.25
) -> float:
    if length > 30:
        length = 30.0
    if length < 0:
        raise ValueError("Sentence length cannot be negative")
    return 1 / (1 + math.exp(-steepness * (length - l50)))


def mattr(text: str, window: int = 20) -> float:
    tokens = text.split()
    n = len(tokens)
    if n == 0:
        return 0.0
    if n < window:
        return len(set(tokens)) / n
    values = []
    for i in range(n - window + 1):
        window_tokens = tokens[i:i + window]
        values.append(len(set(window_tokens)) / window)
    return sum(values) / len(values)


def dale_chall_to_01(score: float, midpoint: float = 7.5, steepness: float = 0.8) -> float:
    score = score - 5
    if score < 0:
        score = 0.0
    return 1 / (1 + math.exp(-steepness * (score - midpoint)))


def fkgl_to_01(fkgl_score: float, midpoint: float = 8.5, steepness: float = 0.7) -> float:
    if fkgl_score < 0:
        fkgl_score = 0.0
    if fkgl_score > 25:
        fkgl_score = 25.0
    return 1 / (1 + math.exp(-steepness * (fkgl_score - midpoint)))


def clean_tweet(tweet: str, clean_punctuation: bool = True) -> str:
    cleaned = str(tweet).strip().lower()
    cleaned = re.sub(r"@\w+", "[user]", cleaned)
    cleaned = re.sub(r"#[\w-]+", "[hashtag]", cleaned)
    cleaned = re.sub(r" &amp", "", cleaned)
    if clean_punctuation:
        cleaned = re.sub(r"[^a-z\s]", "", cleaned)
    else:
        cleaned = re.sub(r"[^a-z\s.,;!?…\"]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def group_label(score: float, threshold: float | None = None) -> str:
    """Return the complexity group; equality belongs to ``low``."""
    cutoff = COMPLEXITY_THRESHOLD if threshold is None else float(threshold)
    return "low" if score <= cutoff else "high"


def score_text(text: str, threshold: float | None = None) -> dict[str, Any]:
    """Compute the CARD complexity score and its components.

    ``threshold`` overrides the fixed cutoff used to derive ``group`` (the
    default is the implemented global cutoff ``COMPLEXITY_THRESHOLD``).
    """
    import textstat

    cleaned = clean_tweet(text)
    cleaned_punct = clean_tweet(text, clean_punctuation=False)
    if not cleaned.strip():
        raise ValueError("Text becomes empty after complexity preprocessing")

    fkgl = textstat.flesch_kincaid_grade(cleaned_punct)
    dale_chall = textstat.dale_chall_readability_score(cleaned)
    mattr_score = mattr(cleaned, 20)
    sentence_length = average_sentence_length(cleaned_punct)

    score = (
        0.3 * fkgl_to_01(fkgl)
        + 0.2 * mattr_score
        + 0.3 * dale_chall_to_01(dale_chall)
        + 0.2 * normalize_sentence_length_saturate(sentence_length)
    )
    return {
        "score": score,
        "fkgl": fkgl,
        "dale_chall": dale_chall,
        "mattr": mattr_score,
        "sentence_length": sentence_length,
        "group": group_label(score, threshold),
    }
