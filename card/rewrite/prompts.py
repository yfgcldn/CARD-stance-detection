"""Prompt loading and formatting for counterfactual rewrites."""

from __future__ import annotations

from pathlib import Path

PROMPT_ROOT = Path(__file__).resolve().parents[2] / "prompts" / "rewrite"

_EMOTION_FILES = {
    "pos_to_neg": "emotion_pos_to_neg.txt",
    "neg_to_pos": "emotion_neg_to_pos.txt",
    "pos_to_neu": "emotion_to_neutral.txt",
    "neg_to_neu": "emotion_to_neutral.txt",
    "neu_to_pos": "emotion_neutral_to_pos.txt",
    "neu_to_neg": "emotion_neutral_to_neg.txt",
}
_COMPLEXITY_FILES = {
    "low_to_high": "complexity_low_to_high.txt",
    "high_to_low": "complexity_high_to_low.txt",
}


def _read(name: str) -> str:
    return (PROMPT_ROOT / name).read_text(encoding="utf-8")


def build_rewrite_messages(
    edit_type: str,
    direction: str,
    text: str,
    target: str,
    stance: str,
    sentiment: str = "",
    new_stance: str = "",
) -> list[dict[str, str]]:
    if edit_type == "emotion":
        if direction not in _EMOTION_FILES:
            raise ValueError(f"Unsupported emotion direction: {direction}")
        user = _read(_EMOTION_FILES[direction]).format(
            sentence=text,
            target=target,
            stance=stance,
            sentiment=sentiment,
        )
        return [
            {"role": "system", "content": _read("emotion_system.txt")},
            {"role": "user", "content": user},
        ]
    if edit_type == "complexity":
        if direction not in _COMPLEXITY_FILES:
            raise ValueError(f"Unsupported complexity direction: {direction}")
        user = _read(_COMPLEXITY_FILES[direction]).format(
            sentence=text,
            target=target,
            stance=stance,
        )
        return [{"role": "user", "content": user}]
    if edit_type == "stance_flip":
        if not new_stance:
            new_stance = "Against" if stance == "Favor" else "Favor"
        user = _read("stance_flip.txt").format(
            target=target,
            stance=stance,
            new_stance=new_stance,
            sentiment=sentiment,
            sentence=text,
        )
        return [{"role": "user", "content": user}]
    raise ValueError(f"Unsupported edit type: {edit_type}")
