"""Shared stance-label normalization.

SemEval-2016 distributes stance labels as ``FAVOR``/``AGAINST``/``NONE``;
P-Stance uses ``Favor``/``Against``; the paper uses ``Favor``/``Against``/
``Neither`` (recorded as ``Neutral`` in the prompt templates).  All modules
that compare or store stance labels should go through this helper.
"""

from __future__ import annotations

from typing import Any

_FAVOR = {"favor", "favour"}
_AGAINST = {"against"}
_NEUTRAL = {"neutral", "neither", "none"}


def normalize_stance(value: Any) -> str:
    """Return the canonical stance label (Favor / Against / Neutral)."""
    text = "" if value is None else str(value).strip()
    low = text.lower()
    if low in _FAVOR:
        return "Favor"
    if low in _AGAINST:
        return "Against"
    if low in _NEUTRAL:
        return "Neutral"
    return text
