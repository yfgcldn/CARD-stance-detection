"""Prompt loading and formatting for audit/revision stages."""

from __future__ import annotations

import json
from pathlib import Path

PROMPT_ROOT = Path(__file__).resolve().parents[2] / "prompts"


def _read(rel: str) -> str:
    return (PROMPT_ROOT / rel).read_text(encoding="utf-8")


def build_judge_messages(kind: str, record: dict) -> list[dict[str, str]]:
    if kind == "bias":
        system_file = "audit/bias_judge_system.txt"
        user_file = "audit/bias_judge_user.txt"
    elif kind == "fact":
        system_file = "audit/fact_judge_system.txt"
        user_file = "audit/fact_judge_user.txt"
    else:
        raise ValueError(f"Unknown judge kind: {kind}")
    user = _read(user_file).format(
        original_text=record.get("text", ""),
        target=record.get("target", ""),
        gold=record.get("stance", record.get("gold_stance", "")),
        reasoning_chain=record.get("reasoning_chain", ""),
        predicted_stance=record.get("predicted_stance", ""),
    )
    return [
        {"role": "system", "content": _read(system_file)},
        {"role": "user", "content": user},
    ]


def _as_report(value: object) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def build_revision_messages(record: dict) -> list[dict[str, str]]:
    user = _read("revision/revision_user.txt").format(
        original_text=record.get("text", ""),
        target=record.get("target", ""),
        gold=record.get("stance", record.get("gold_stance", "")),
        reasoning_chain=record.get("reasoning_chain", ""),
        predicted_stance=record.get("predicted_stance", ""),
        bias_report=_as_report(record.get("bias_report", "")),
        fact_report=_as_report(record.get("fact_report", "")),
    )
    return [
        {"role": "system", "content": _read("revision/revision_system.txt")},
        {"role": "user", "content": user},
    ]
