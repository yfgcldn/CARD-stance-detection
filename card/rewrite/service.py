"""Counterfactual rewrite execution, filtering, and batch helpers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from rapidfuzz.distance import DamerauLevenshtein as DL

from ..api import chat_completion
from ..config import Settings
from ..data.complexity import COMPLEXITY_THRESHOLD, score_text
from ..data.loader import read_jsonl, write_jsonl
from .prompts import build_rewrite_messages

_EXPECTED_SENTIMENT = {
    "pos_to_neg": "Negative",
    "neg_to_pos": "Positive",
    "pos_to_neu": "Neutral",
    "neg_to_neu": "Neutral",
    "neu_to_pos": "Positive",
    "neu_to_neg": "Negative",
}

_EMOTION_OPTIONS = {
    "Positive": ["pos_to_neg", "pos_to_neu"],
    "Negative": ["neg_to_pos", "neg_to_neu"],
    "Neutral": ["neu_to_pos", "neu_to_neg"],
}
_SENTIMENT_ALIASES = {
    "positive": "Positive", "pos": "Positive",
    "negative": "Negative", "neg": "Negative",
    "neutral": "Neutral", "neu": "Neutral", "none": "Neutral",
}

_SENTIMENT_CHECK_PROMPT = (
    "Classify the overall sentiment of the entire text (not target-specific).\n"
    "Return exactly one label: Positive, Neutral, or Negative.\n"
    "No explanation.\n"
    "Text: \"{text}\""
)


def normalize_sentiment(value: Any) -> str:
    """Return the canonical sentiment label or an empty string."""
    return _SENTIMENT_ALIASES.get(str(value or "").strip().lower(), "")


def emotion_directions(sentiment: Any) -> list[str]:
    """All sentiment-rewrite directions allowed for the given original sentiment."""
    canonical = normalize_sentiment(sentiment)
    if not canonical:
        raise ValueError(
            "Emotion rewrite requires sentiment in {Positive, Negative, Neutral}; got "
            f"{sentiment!r}. Run annotate-sentiment first or provide 'sentiment' in prepared.jsonl."
        )
    return list(_EMOTION_OPTIONS[canonical])


def complexity_direction(record: dict[str, Any], threshold: float | None = None) -> str:
    """Direction of the complexity rewrite for a record (low->high or high->low)."""
    label = str(record.get("complexity_label") or "").strip().lower()
    if label not in ("low", "high"):
        text = str(record.get("text", ""))
        cutoff = COMPLEXITY_THRESHOLD if threshold is None else float(threshold)
        try:
            label = "low" if score_text(text, threshold=cutoff)["score"] <= cutoff else "high"
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                f"Cannot determine complexity label for record {record.get('sample_id')!r}: {exc}"
            ) from exc
    return "low_to_high" if label == "low" else "high_to_low"


def dl_ratio(original: str, rewritten: str) -> float:
    """Unrestricted character-level DL distance / longer text length."""
    a, b = str(original), str(rewritten)
    if not a or not b:
        return 0.0
    return DL.distance(a, b) / max(1, len(a), len(b))


def _classify_sentiment(settings: Settings, text: str) -> str:
    model = settings.sentiment_model
    if not model:
        raise RuntimeError(
            "Sentiment model is not configured; set CARD_SENTIMENT_MODEL "
            "(or api.sentiment_model in configs/pipeline/rewrite.yaml)."
        )
    settings.require_api(model)
    raw = chat_completion(
        settings,
        [
            {"role": "system", "content": settings.sentiment_system_prompt},
            {"role": "user", "content": _SENTIMENT_CHECK_PROMPT.format(text=text)},
        ],
        model=model,
        temperature=settings.sentiment_temperature,
        max_tokens=settings.sentiment_max_tokens,
    ).strip()
    cleaned = raw.strip("\"'`* \n\r\t.")
    for label in ("Positive", "Neutral", "Negative"):
        if cleaned.lower() == label.lower():
            return label
    for label in ("Positive", "Neutral", "Negative"):
        if label.lower() in raw.lower():
            return label
    raise ValueError(f"Unrecognized sentiment label: {raw!r}")


def classify_sentiment(settings: Settings, text: str) -> str:
    return _classify_sentiment(settings, text)


def annotate_sentiment_file(
    settings: Settings,
    input_path: str | Path,
    output_path: str | Path,
    limit: int | None = None,
    workers: int = 2,
) -> list[dict[str, Any]]:
    """Add a ``sentiment_pred`` field to each JSONL record."""
    records = read_jsonl(input_path)
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")
    if limit is not None:
        records = records[:limit]
    if not records:
        raise ValueError(f"No input records found in {input_path}")

    def one(rec: dict[str, Any]) -> dict[str, Any]:
        out = dict(rec)
        # A user-supplied sentiment label is kept as-is; only empty/unknown
        # labels are annotated through the API.
        existing = normalize_sentiment(rec.get("sentiment"))
        if existing:
            out["sentiment_pred"] = existing
            return out
        text = str(rec.get("rewritten_text") or rec.get("text", ""))
        try:
            out["sentiment_pred"] = classify_sentiment(settings, text)
        except Exception as exc:  # noqa: BLE001
            out["sentiment_error"] = str(exc)
        return out

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(one, records))
    write_jsonl(output_path, results)
    return results


def _record_sentiment(record: dict[str, Any]) -> str:
    return str(
        record.get("sentiment_pred")
        or record.get("sentiment")
        or record.get("sentiment_result")
        or ""
    )


def rewrite_record(
    settings: Settings,
    record: dict[str, Any],
    edit_type: str | None = None,
    direction: str | None = None,
) -> dict[str, Any]:
    text = str(record.get("text", ""))
    target = str(record.get("target", ""))
    stance = str(record.get("stance", record.get("gold_stance", "")))
    sentiment = _record_sentiment(record)
    edit_type = edit_type or record.get("edit_type") or "emotion"
    if edit_type == "both":
        edit_type = "emotion"
    direction = direction or record.get("direction") or ""
    if not direction:
        if edit_type == "complexity":
            direction = complexity_direction(record, settings.complexity_threshold)
        elif edit_type == "emotion":
            direction = emotion_directions(sentiment)[0]
        elif edit_type == "stance_flip":
            direction = ""
        else:
            raise ValueError(f"Unsupported edit type: {edit_type}")
    new_stance = str(record.get("new_stance", ""))

    messages = build_rewrite_messages(
        edit_type=edit_type,
        direction=direction,
        text=text,
        target=target,
        stance=stance,
        sentiment=sentiment,
        new_stance=new_stance,
    )
    model = settings.rewrite_model
    settings.require_api(model)
    rewritten = chat_completion(
        settings,
        messages,
        model=model,
        temperature=settings.rewrite_temperature,
        top_p=settings.rewrite_top_p,
        max_tokens=settings.rewrite_max_tokens,
    ).strip()

    ratio = dl_ratio(text, rewritten)
    out = dict(record)
    out.update({
        "edit_type": edit_type,
        "direction": direction,
        "rewritten_text": rewritten,
        "dl_ratio": ratio,
        "nonempty": bool(rewritten.strip()),
        "not_identical": rewritten.strip() != text.strip(),
    })

    rule_pass = out["nonempty"] and out["not_identical"] and ratio > settings.dl_ratio_threshold
    if edit_type == "emotion":
        expected = _EXPECTED_SENTIMENT.get(direction, "")
        checked = _classify_sentiment(settings, rewritten)
        out["sentiment_expected"] = expected
        out["sentiment_rewritten"] = checked
        out["sentiment_match"] = bool(expected) and checked == expected
        rule_pass = rule_pass and out["sentiment_match"]
    elif edit_type == "complexity":
        try:
            cutoff = settings.complexity_threshold
            orig_score = score_text(text, threshold=cutoff)["score"]
            new_score = score_text(rewritten, threshold=cutoff)["score"]
            orig_label = "low" if orig_score <= cutoff else "high"
            new_label = "low" if new_score <= cutoff else "high"
            want = ("low", "high") if direction == "low_to_high" else ("high", "low")
            crosses = (orig_label, new_label) == want and abs(new_score - orig_score) > settings.complexity_delta_threshold
            out["complexity_score_orig"] = orig_score
            out["complexity_score_rewritten"] = new_score
            out["complexity_pass"] = crosses
        except Exception as exc:  # noqa: BLE001
            out["complexity_pass"] = False
            out["complexity_error"] = str(exc)
        rule_pass = rule_pass and bool(out.get("complexity_pass"))
    out["rule_pass"] = bool(rule_pass)
    return out


def expand_edit_specs(
    record: dict[str, Any],
    edit_type: str | None = None,
    direction: str | None = None,
    threshold: float | None = None,
) -> list[tuple[str, str]]:
    """Return the (edit_type, direction) rewrites to generate for one record.

    With no explicit ``edit_type``/``direction`` a ``both`` record expands to
    all sentiment directions for its polarity plus one complexity direction,
    matching the paper's augmentation pools.  An explicit direction produces a
    single rewrite.
    """
    et = (edit_type or record.get("edit_type") or "both").strip().lower()
    if direction:
        if et in ("", "both"):
            if direction in ("low_to_high", "high_to_low"):
                et = "complexity"
            elif direction == "stance_flip":
                et = "stance_flip"
            else:
                et = "emotion"
        return [(et, direction)]
    specs: list[tuple[str, str]] = []
    if et in ("emotion", "both"):
        try:
            dirs = emotion_directions(_record_sentiment(record))
        except ValueError:
            if et == "emotion":
                raise
            dirs = []
        for d in dirs:
            specs.append(("emotion", d))
    if et in ("complexity", "both"):
        specs.append(("complexity", complexity_direction(record, threshold)))
    if et == "stance_flip":
        specs.append(("stance_flip", ""))
    if not specs:
        raise ValueError(f"Unsupported edit type: {et!r}")
    return specs


def _spec_suffix(edit_type: str, direction: str) -> str:
    if edit_type == "complexity":
        return f"complexity-{direction}"
    if edit_type == "emotion":
        return f"emotion-{direction}"
    return "stance-flip"


def _rewrite_one(args: tuple[int, dict[str, Any], Settings, str, str, str, str]) -> tuple[int, dict[str, Any]]:
    idx, rec, settings, edit_type, direction, out_sid, original_sid = args
    try:
        out = rewrite_record(settings, rec, edit_type=edit_type, direction=direction)
        out["original_sample_id"] = original_sid
        out["sample_id"] = out_sid
        return idx, out
    except Exception as exc:  # noqa: BLE001
        failed = dict(rec)
        failed.update({
            "edit_type": edit_type or rec.get("edit_type") or "emotion",
            "direction": direction or rec.get("direction") or "",
            "sample_id": out_sid,
            "original_sample_id": original_sid,
            "error": str(exc),
            "rule_pass": False,
        })
        return idx, failed


def rewrite_file(
    settings: Settings,
    input_path: str | Path,
    output_path: str | Path,
    edit_type: str | None = None,
    direction: str | None = None,
    limit: int | None = None,
    workers: int = 8,
) -> list[dict[str, Any]]:
    records = read_jsonl(input_path)
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")
    if limit is not None:
        records = records[:limit]
    if not records:
        raise ValueError(f"No input records found in {input_path}")
    tasks: list[tuple[int, dict[str, Any], Settings, str, str, str, str]] = []
    failed: list[tuple[int, dict[str, Any]]] = []
    used: set[str] = set()
    for i, rec in enumerate(records):
        base = str(rec.get("sample_id") or rec.get("ID") or f"R{i}")
        try:
            specs = expand_edit_specs(rec, edit_type, direction, settings.complexity_threshold)
        except Exception as exc:  # noqa: BLE001
            row = dict(rec)
            row.update({"error": str(exc), "rule_pass": False, "original_sample_id": base})
            failed.append((i, row))
            continue
        for et, d in specs:
            out_sid = f"{base}-{_spec_suffix(et, d)}"
            if out_sid in used:
                n = 2
                while f"{out_sid}-{n}" in used:
                    n += 1
                out_sid = f"{out_sid}-{n}"
            used.add(out_sid)
            tasks.append((i, rec, settings, et, d, out_sid, base))
    results: list[tuple[int, dict[str, Any]]] = list(failed)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results.extend(pool.map(_rewrite_one, tasks))
    results.sort(key=lambda pair: pair[0])
    final = [r for _, r in results if r is not None]
    write_jsonl(output_path, final)
    return final
