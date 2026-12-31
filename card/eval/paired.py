"""Joint accuracy on paired original-rewrite items (paper Section 5.6, App F).

A pair is correct only when both the original text and its rewrite are judged
correctly.  The human-verified pairs are not redistributed with this
repository; a pairs JSONL has to be supplied by the user.  Each pair record
contains:

    {"original_id": "...", "rewrite_id": "...",
     "edit_type": "sentiment | complexity | reversal",
     "gold_original": "Favor", "gold_rewrite": "Against",
     "benchmark": "SemEval-2016 | P-Stance"}

``gold_original``/``gold_rewrite`` may be omitted when the prediction records
carry a gold field (``stance`` / ``gold_stance`` / ``label``).
"""

from __future__ import annotations

from typing import Any

from ..data.labels import normalize_stance

_ID_KEYS = ("ID", "id", "response_id", "sample_id", "uid", "example_id", "key")
_GOLD_KEYS = ("stance", "gold_stance", "label", "gold")


def _canonical_edit_type(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in ("reversal", "stance_flip", "flip", "reverse"):
        return "reversal"
    if text.startswith("sent"):
        return "sentiment"
    if text.startswith("comp") or text.startswith("density"):
        return "complexity"
    return text or "unknown"


def _index_predictions(records: list[dict[str, Any]], id_key: str | None = None) -> dict[str, dict[str, Any]]:
    keys = (id_key,) if id_key else _ID_KEYS
    for key in keys:
        values = [str(r.get(key, "")).strip() for r in records]
        if values and all(values) and len(set(values)) == len(values):
            return {str(r.get(key, "")).strip(): r for r in records}
    raise ValueError(
        "joint accuracy requires a unique sample identifier on the prediction "
        "records (e.g. ID, id, response_id, sample_id)"
    )


def _gold_value(record: dict[str, Any] | None, explicit: Any) -> str:
    if explicit not in (None, ""):
        return normalize_stance(explicit)
    if record is None:
        return ""
    for key in _GOLD_KEYS:
        if record.get(key) not in (None, ""):
            return normalize_stance(record.get(key))
    return ""


def _pred_value(record: dict[str, Any] | None) -> str:
    if record is None:
        return ""
    return normalize_stance(record.get("predicted_stance", record.get("pred_stance", "")))


def joint_accuracy(
    original_records: list[dict[str, Any]],
    rewrite_records: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    id_key: str | None = None,
) -> dict[str, Any]:
    """Compute joint accuracy over original/rewrite prediction lists."""
    if not pairs:
        raise ValueError("No pairs supplied for joint accuracy")
    orig_index = _index_predictions(original_records, id_key)
    rew_index = _index_predictions(rewrite_records, id_key)
    total = 0
    correct = 0
    by_type: dict[str, dict[str, int]] = {}
    by_benchmark: dict[str, dict[str, int]] = {}
    for pair in pairs:
        oid = str(pair.get("original_id", "")).strip()
        rid = str(pair.get("rewrite_id", "")).strip()
        if not oid or not rid:
            raise ValueError("Each pair requires non-empty original_id and rewrite_id")
        o = orig_index.get(oid)
        r = rew_index.get(rid)
        if o is None:
            raise ValueError(f"Missing original prediction for pair id: {oid!r}")
        if r is None:
            raise ValueError(f"Missing rewrite prediction for pair id: {rid!r}")
        gold_o = _gold_value(o, pair.get("gold_original"))
        gold_r = _gold_value(r, pair.get("gold_rewrite"))
        if not gold_o or not gold_r:
            raise ValueError(
                f"Missing gold stance for pair ({oid!r}, {rid!r}); provide "
                "gold_original/gold_rewrite or stance fields on predictions"
            )
        ok = bool(_pred_value(o) == gold_o and _pred_value(r) == gold_r)
        total += 1
        correct += int(ok)
        et = _canonical_edit_type(pair.get("edit_type"))
        by_type.setdefault(et, {"n": 0, "correct": 0})
        by_type[et]["n"] += 1
        by_type[et]["correct"] += int(ok)
        bench = str(pair.get("benchmark", "")).strip()
        if bench:
            by_benchmark.setdefault(bench, {"n": 0, "correct": 0})
            by_benchmark[bench]["n"] += 1
            by_benchmark[bench]["correct"] += int(ok)

    def _rate(entry: dict[str, int]) -> dict[str, Any]:
        return {
            "n": entry["n"],
            "correct": entry["correct"],
            "accuracy": entry["correct"] / entry["n"] if entry["n"] else 0.0,
        }

    result: dict[str, Any] = {
        "n_pairs": total,
        "n_correct": correct,
        "overall": correct / total if total else 0.0,
        "by_edit_type": {k: _rate(v) for k, v in sorted(by_type.items())},
    }
    if by_benchmark:
        result["by_benchmark"] = {k: _rate(v) for k, v in sorted(by_benchmark.items())}
    return result
