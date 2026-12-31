"""Sample multiple rationale-first responses per input post.

In a GPU environment this stage can use a local base model. In the CPU smoke
configuration it calls a configured base-model endpoint through the same
OpenAI-compatible API client used elsewhere.
"""

from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..api import chat_completion, extract_json_object
from ..config import Settings
from ..data.loader import read_jsonl, write_jsonl


def _fill_stance_template(template: str, text: str, target: str) -> str:
    values = {"text": text, "target": target}
    return re.sub(
        r"\{(text|target)\}",
        lambda match: values[match.group(1)],
        template,
    )


def _load_stance_prompt(settings: Settings) -> tuple[str, str]:
    root = settings.prompts_dir / "stance"
    system = (root / "rationale_system.txt").read_text(encoding="utf-8")
    user = (root / "rationale_user.txt").read_text(encoding="utf-8")
    return system, user


def _normalize_stance(stance: str) -> str:
    mapping = {"favor": "Favor", "against": "Against", "neutral": "Neutral"}
    return mapping.get(stance.strip().lower(), stance.strip())


def _parse_stance_response(raw: str) -> tuple[str, str]:
    valid_stances = {"Favor", "Against", "Neutral"}
    try:
        obj = extract_json_object(raw)
        reasoning = str(obj.get("Reasoning", obj.get("reasoning", ""))).strip()
        stance = _normalize_stance(str(obj.get("Stance", obj.get("stance", ""))))
        if stance not in valid_stances:
            raise ValueError(f"Invalid stance label: {stance!r}")
        return reasoning, stance
    except Exception:  # noqa: BLE001
        reasoning_match = re.search(r'"Reasoning"\s*:\s*"(.*?)"', raw, re.S)
        stance_match = re.search(r'"Stance"\s*:\s*"(Favor|Against|Neutral)"', raw)
        if reasoning_match and stance_match:
            return reasoning_match.group(1), _normalize_stance(stance_match.group(1))
        raise


def _sample_one(
    settings: Settings,
    record: dict[str, Any],
    n_samples: int,
    system: str,
    user_template: str,
) -> list[dict[str, Any]]:
    text = str(record.get("text", ""))
    target = str(record.get("target", ""))
    stance = str(record.get("stance", record.get("gold_stance", "")))
    model = settings.base_model
    settings.require_api(model)
    base_user = _fill_stance_template(user_template, text, target)
    out = []
    for k in range(n_samples):
        reasoning = ""
        predicted = ""
        last_err: Exception | None = None
        for attempt in range(3):
            raw = chat_completion(
                settings,
                [{"role": "system", "content": system}, {"role": "user", "content": base_user}],
                model=model,
                temperature=settings.sample_temperature,
                top_p=settings.sample_top_p,
                max_tokens=settings.sample_max_tokens,
                json_mode=settings.sample_json_mode,
                enable_thinking=settings.sample_enable_thinking,
            )
            try:
                reasoning, predicted = _parse_stance_response(raw)
                if reasoning and predicted:
                    break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                reasoning, predicted = "", ""
        if not reasoning or not predicted:
            # A single unparseable draw is recorded as a failed sample row and
            # skipped; the other draws of this input are kept.
            failed = dict(record)
            failed.update({
                "sample_id": record.get("sample_id", record.get("ID", "")),
                "response_id": f"{record.get('sample_id', record.get('ID', ''))}-r{k}",
                "sample_index": k,
                "error": f"Could not parse stance response after retries: {last_err}",
                "source_type": record.get("source_type", "train"),
            })
            out.append(failed)
            continue
        row = dict(record)
        row.update({
            "sample_id": record.get("sample_id", record.get("ID", "")),
            "response_id": f"{record.get('sample_id', record.get('ID', ''))}-r{k}",
            "sample_index": k,
            "reasoning_chain": reasoning,
            "predicted_stance": predicted,
            "source_type": record.get("source_type", "train"),
        })
        out.append(row)
    return out


def sample_responses_file(
    settings: Settings,
    input_path: str | Path,
    output_path: str | Path,
    n_samples: int = 3,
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
    if n_samples <= 0:
        raise ValueError("n_samples must be a positive integer")
    system, user_template = _load_stance_prompt(settings)
    tasks = [(rec, n_samples, system, user_template) for rec in records]
    results: list[dict[str, Any]] = []
    errors: list[tuple[int, str]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = []
        for i, (rec, n, sys_p, usr) in enumerate(tasks):
            futures.append((i, rec, pool.submit(_sample_one, settings, rec, n, sys_p, usr)))
        rows_by_idx: dict[int, list[dict[str, Any]]] = {}
        for i, rec, fut in futures:
            try:
                rows_by_idx[i] = fut.result()
            except Exception as exc:  # noqa: BLE001
                errors.append((i, str(exc)))
                failed = dict(rec)
                failed.update({"sample_id": rec.get("sample_id", rec.get("ID", "")), "error": str(exc)})
                rows_by_idx[i] = [failed]
    for i in range(len(records)):
        results.extend(rows_by_idx.get(i, []))
    write_jsonl(output_path, results)
    if errors:
        print(
            f"Warning: sampling failed for {len(errors)} input(s); failed rows are kept "
            f"with an 'error' field and will be discarded by the audit/build stages. "
            f"First error: {errors[0][1]}",
            file=sys.stderr,
        )
    return results
