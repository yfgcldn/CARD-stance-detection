"""Multi-agent audit: bias judge, fact judge, and reasoning-chain revision."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from ..api import chat_completion, extract_json_object
from ..config import Settings
from ..data.labels import normalize_stance
from ..data.loader import read_jsonl, write_jsonl
from .prompts import build_judge_messages, build_revision_messages


def _to_bool(value: Any, default: bool = True) -> bool:
    """Interpret common JSON-ish boolean encodings without bool('false') pitfalls."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "yes", "1"):
            return True
        if text in ("false", "no", "0", "", "none", "null"):
            return False
    return default


def _fallback_bias(raw: str) -> dict[str, Any] | None:
    match = re.search(r'"has_bias"\s*:\s*(true|false)', raw, re.IGNORECASE)
    if match:
        return {
            "has_bias": match.group(1).lower() == "true",
            "biases": [],
            "summary": "salvaged from non-strict JSON response",
        }
    return None


def _fallback_fact(raw: str) -> dict[str, Any] | None:
    match = re.search(r'"Fact-Check"\s*:\s*"?(pass|fail)"?', raw, re.IGNORECASE)
    if match:
        return {
            "Fact-Check": match.group(1).lower(),
            "Findings": [],
            "summary": "salvaged from non-strict JSON response",
        }
    return None


def _fallback_revision(raw: str) -> dict[str, Any] | None:
    status = re.search(r'"Whether Revised"\s*:\s*"([^"]*)"', raw)
    result = re.search(r'"Revision Result"\s*:\s*"(.*?)"\s*,\s*"New Answer"', raw, re.S)
    answer = re.search(r'"New Answer"\s*:\s*"([^"]*)"', raw)
    if status or answer:
        return {
            "Whether Revised": status.group(1) if status else "Completed",
            "Revision Result": result.group(1) if result else "",
            "New Answer": answer.group(1) if answer else "",
        }
    return None


def _chat_json(
    settings: Settings,
    messages: list[dict[str, str]],
    model: str,
    temperature: float | None,
    fallback: Callable[[str], dict[str, Any] | None] | None = None,
    json_mode: bool = True,
    max_tokens: int | None = None,
) -> tuple[str, dict[str, Any]]:
    """Call the model and retry if the response is not a parseable JSON object."""
    last_err: Exception | None = None
    last_raw = ""
    for attempt in range(3):
        request_messages = messages
        if attempt:
            request_messages = messages + [
                {"role": "assistant", "content": last_raw[:4000]},
                {
                    "role": "user",
                    "content": (
                        "Your previous response was not valid JSON. Return only a "
                        "single valid JSON object that matches the requested schema, "
                        "with no text before or after it."
                    ),
                },
            ]
        raw = chat_completion(
            settings,
            request_messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens or settings.max_tokens,
            json_mode=json_mode,
        )
        last_raw = raw
        try:
            return raw, extract_json_object(raw)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    if fallback is not None:
        parsed = fallback(last_raw)
        if parsed is not None:
            return last_raw, parsed
    raise RuntimeError(f"Could not parse model JSON after retries: {last_err}")


def run_judge(settings: Settings, record: dict[str, Any], kind: str) -> dict[str, Any]:
    model = settings.judge_model
    if not model:
        raise RuntimeError(
            "Judge model is not configured; set CARD_JUDGE_MODEL (or api.judge_model) "
            "for the audit stage."
        )
    settings.require_api(model)
    messages = build_judge_messages(kind, record)
    fallback = _fallback_bias if kind == "bias" else _fallback_fact
    raw, parsed = _chat_json(
        settings, messages, model, settings.judge_temperature, fallback,
        json_mode=settings.judge_json_mode,
        max_tokens=settings.judge_max_tokens,
    )
    return {"raw": raw, "parsed": parsed}


def revise_record(settings: Settings, record: dict[str, Any]) -> dict[str, Any]:
    model = settings.rewrite_model
    if not model:
        raise RuntimeError(
            "Revision model is not configured; set CARD_REVISION_MODEL "
            "(or api.revision_model in configs/pipeline/multi_agent.yaml)."
        )
    settings.require_api(model)
    messages = build_revision_messages(record)
    raw, parsed = _chat_json(
        settings, messages, model, settings.revision_temperature, _fallback_revision,
        json_mode=settings.revision_json_mode,
        max_tokens=settings.revision_max_tokens,
    )
    out = dict(record)
    out["revision_raw"] = raw
    out["revision"] = parsed
    out["whether_revised"] = parsed.get("Whether Revised", parsed.get("Whether_Revised", ""))
    out["revision_result"] = parsed.get("Revision Result", parsed.get("Revision_Result", ""))
    out["new_answer"] = parsed.get("New Answer", parsed.get("New_Answer", ""))
    return out


def audit_record(settings: Settings, record: dict[str, Any]) -> dict[str, Any]:
    out = dict(record)
    gold = normalize_stance(out.get("stance", out.get("gold_stance", "")))
    predicted = normalize_stance(out.get("predicted_stance", ""))
    if out.get("error") or not str(out.get("reasoning_chain", "")).strip() or predicted not in ("Favor", "Against", "Neutral"):
        # A failed sampling record (or one without a usable response) cannot be
        # audited; it is recorded as failed and later discarded by build-data.
        out["audit_pass"] = False
        out["whether_revised"] = "Failed"
        out["audit_error"] = str(out.get("audit_error") or out.get("error") or "missing reasoning_chain or predicted_stance")
        return out
    if settings.judge_parallel:
        with ThreadPoolExecutor(max_workers=2) as judge_pool:
            bias_future = judge_pool.submit(run_judge, settings, out, "bias")
            fact_future = judge_pool.submit(run_judge, settings, out, "fact")
            bias = bias_future.result()
            fact = fact_future.result()
    else:
        bias = run_judge(settings, out, "bias")
        fact = run_judge(settings, out, "fact")
    out["bias_report"] = bias["parsed"]
    out["fact_report"] = fact["parsed"]
    out["bias_raw"] = bias["raw"]
    out["fact_raw"] = fact["raw"]

    has_bias = _to_bool(bias["parsed"].get("has_bias"), default=True)
    fact_status = str(fact["parsed"].get("Fact-Check", "")).strip().lower()
    out["audit_pass"] = (not has_bias) and fact_status == "pass" and predicted == gold

    if out["audit_pass"]:
        out["whether_revised"] = "No Need"
        out["revision_result"] = ""
        out["new_answer"] = predicted
    else:
        revised = revise_record(settings, out)
        out.update({
            "whether_revised": revised.get("whether_revised", "Completed"),
            "revision_result": revised.get("revision_result", ""),
            "new_answer": revised.get("new_answer", ""),
            "revision_raw": revised.get("revision_raw", ""),
            "revision": revised.get("revision", {}),
        })
    return out


def _audit_one(args: tuple[int, dict[str, Any], Settings]) -> tuple[int, dict[str, Any]]:
    idx, rec, settings = args
    try:
        return idx, audit_record(settings, rec)
    except Exception as exc:  # noqa: BLE001
        failed = dict(rec)
        failed["audit_error"] = str(exc)
        failed["audit_pass"] = False
        failed["whether_revised"] = "Failed"
        return idx, failed


def audit_file(
    settings: Settings,
    input_path: str | Path,
    output_path: str | Path,
    limit: int | None = None,
    workers: int = 2,
) -> list[dict[str, Any]]:
    records = read_jsonl(input_path)
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")
    if limit is not None:
        records = records[:limit]
    if not records:
        raise ValueError(f"No input records found in {input_path}")
    tasks = [(i, rec, settings) for i, rec in enumerate(records)]
    results: list[dict[str, Any] | None] = [None] * len(records)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for idx, out in pool.map(_audit_one, tasks):
            results[idx] = out
    final = [r for r in results if r is not None]
    write_jsonl(output_path, final)
    return final
