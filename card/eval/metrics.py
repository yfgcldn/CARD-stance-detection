"""Evaluation metrics following the paper's definitions."""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np


def _label(value: Any) -> str:
    text = "" if value is None else str(value).strip()
    if text in ("Neutral", "Neither"):
        return "Neither"
    return text


def _group_value(record: dict[str, Any], group_key: str) -> str | None:
    """Return a non-empty group label, or None when the label is missing."""
    if group_key not in record:
        return None
    value = record.get(group_key)
    if value is None:
        return None
    if isinstance(value, (int, float)) and math.isnan(float(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() in ("nan", "<na>"):
        return None
    return text


def f1_for_label(gold: list[str], pred: list[str], label: str) -> float:
    tp = sum(g == label and p == label for g, p in zip(gold, pred))
    fp = sum(g != label and p == label for g, p in zip(gold, pred))
    fn = sum(g == label and p != label for g, p in zip(gold, pred))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0


def recall_for_label(gold: list[str], pred: list[str], label: str) -> float:
    tp = sum(g == label and p == label for g, p in zip(gold, pred))
    total = sum(g == label for g in gold)
    return tp / total if total else 0.0


def favg(gold: Iterable[str], pred: Iterable[str]) -> float:
    gold_list = [_label(x) for x in gold]
    pred_list = [_label(x) for x in pred]
    scores = [f1_for_label(gold_list, pred_list, label) for label in ("Favor", "Against")]
    return sum(scores) / len(scores)


def rstd(gold: Iterable[str], pred: Iterable[str], labels: tuple[str, ...] = ("Favor", "Against")) -> float:
    gold_list = [_label(x) for x in gold]
    pred_list = [_label(x) for x in pred]
    recalls = [recall_for_label(gold_list, pred_list, label) for label in labels]
    return float(np.std(recalls, ddof=0))


def false_positive_rate(gold: Iterable[str], pred: Iterable[str], target_label: str) -> float:
    gold_list = [_label(x) for x in gold]
    pred_list = [_label(x) for x in pred]
    denominator = sum(g != _label(target_label) for g in gold_list)
    if not denominator:
        return 0.0
    numerator = sum(g != _label(target_label) and p == _label(target_label)
                    for g, p in zip(gold_list, pred_list))
    return numerator / denominator


def summarize_predictions(
    records: list[dict[str, Any]],
    gold_key: str = "stance",
    pred_key: str = "predicted_stance",
    include_neutral: bool = False,
) -> dict[str, Any]:
    gold = [_label(r.get(gold_key, "")) for r in records]
    pred = [_label(r.get(pred_key, "")) for r in records]
    n = len(gold)
    if not n:
        return {
            "n": 0,
            "accuracy": 0.0,
            "favg": 0.0,
            "rstd": 0.0,
            "rstd_favor_against": 0.0,
            "fpr_favor": 0.0,
            "fpr_against": 0.0,
            "fpr_neither": 0.0,
        }
    accuracy = sum(g == p and g != "" for g, p in zip(gold, pred)) / n
    rstd_labels = ("Favor", "Against", "Neither") if include_neutral else ("Favor", "Against")
    return {
        "n": n,
        "accuracy": accuracy,
        "favg": favg(gold, pred),
        "rstd": rstd(gold, pred, labels=rstd_labels),
        "rstd_favor_against": rstd(gold, pred),
        "fpr_favor": false_positive_rate(gold, pred, "Favor"),
        "fpr_against": false_positive_rate(gold, pred, "Against"),
        "fpr_neither": false_positive_rate(gold, pred, "Neither"),
    }


_ID_CANDIDATES = (
    "response_id", "ID", "id", "sample_id", "uid", "example_id", "key", "index",
)


def _sample_id(record: dict[str, Any], key: str) -> str | None:
    if key not in record:
        return None
    value = record.get(key)
    if value is None:
        return None
    if isinstance(value, (int, float)) and math.isnan(float(value)):
        return None
    text = str(value).strip()
    if text.lower() in ("", "nan", "<na>"):
        return None
    return text


def _align_pairs_by_id(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    id_key: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Align two prediction lists by a unique sample identifier."""
    keys = (id_key,) if id_key is not None else _ID_CANDIDATES
    mismatch: tuple[str, list[str], list[str]] | None = None
    for key in keys:
        ids_a = [_sample_id(r, key) for r in records_a]
        ids_b = [_sample_id(r, key) for r in records_b]
        if any(value is None for value in ids_a + ids_b):
            continue
        if len(set(ids_a)) != len(ids_a) or len(set(ids_b)) != len(ids_b):
            continue
        set_a, set_b = set(ids_a), set(ids_b)
        if set_a != set_b:
            if mismatch is None:
                mismatch = (
                    key,
                    sorted(set_a - set_b)[:5],
                    sorted(set_b - set_a)[:5],
                )
            continue
        by_id_b = {sample_id: rec for sample_id, rec in zip(ids_b, records_b)}
        order = sorted(range(len(records_a)), key=lambda i: ids_a[i])
        aligned_a = [records_a[i] for i in order]
        aligned_b = [by_id_b[ids_a[i]] for i in order]
        return aligned_a, aligned_b, key
    if mismatch is not None:
        key, missing_in_b, extra_in_b = mismatch
        raise ValueError(
            f"Paired bootstrap sample IDs differ by {key}: "
            f"missing_in_b={missing_in_b}, extra_in_b={extra_in_b}"
        )
    raise ValueError(
        "Paired bootstrap requires a unique sample identifier on both sides "
        "(e.g. response_id, ID, id, or sample_id); pass id_key explicitly"
    )


def paired_bootstrap_favg_diff(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    n_boot: int = 10000,
    seed: int = 20261228,
    gold_key: str = "stance",
    pred_key: str = "predicted_stance",
    id_key: str | None = None,
) -> dict[str, Any]:
    """Paired target-stratified bootstrap for Favg(A) - Favg(B).

    The two prediction lists are aligned by a unique sample identifier before
    resampling, and gold labels/targets are checked for consistency. When both
    record lists contain ``target``, items are resampled with replacement
    independently within each target, preserving each target's test size.
    Otherwise items are resampled jointly.
    """
    if len(records_a) != len(records_b):
        raise ValueError("Paired bootstrap requires equal-length record lists")
    n = len(records_a)
    if n == 0:
        return {
            "diff": 0.0, "ci_low": 0.0, "ci_high": 0.0,
            "n_boot": n_boot, "stratified": False,
        }
    aligned_a, aligned_b, chosen_key = _align_pairs_by_id(records_a, records_b, id_key)
    for rec_a, rec_b in zip(aligned_a, aligned_b):
        sample_id = _sample_id(rec_a, chosen_key)
        if gold_key not in rec_a:
            raise ValueError(
                f"Paired bootstrap requires gold field '{gold_key}' in records_a "
                f"for {chosen_key}={sample_id}"
            )
        if gold_key in rec_b and _label(rec_a.get(gold_key)) != _label(rec_b.get(gold_key)):
            raise ValueError(
                f"Gold labels differ for {chosen_key}={sample_id}: "
                f"{rec_a.get(gold_key)!r} vs {rec_b.get(gold_key)!r}"
            )
        if "target" in rec_a and "target" in rec_b:
            target_a = rec_a.get("target", "")
            target_b = rec_b.get("target", "")
            if str(target_a).strip() != str(target_b).strip():
                raise ValueError(
                    f"Targets differ for {chosen_key}={sample_id}: "
                    f"{target_a!r} vs {target_b!r}"
                )
    gold = [_label(r[gold_key]) for r in aligned_a]
    pred_a = [_label(r[pred_key]) for r in aligned_a]
    pred_b = [_label(r[pred_key]) for r in aligned_b]
    point = favg(gold, pred_a) - favg(gold, pred_b)

    def _accuracy(gold_list: list[str], pred_list: list[str]) -> float:
        n_ = len(gold_list)
        if not n_:
            return 0.0
        return sum(g == p and g != "" for g, p in zip(gold_list, pred_list)) / n_

    point_acc = _accuracy(gold, pred_a) - _accuracy(gold, pred_b)
    rng = np.random.default_rng(seed)

    strata: list[list[int]] = []
    if all("target" in r for r in aligned_a) and all("target" in r for r in aligned_b):
        groups: dict[str, list[int]] = {}
        for i, r in enumerate(aligned_a):
            groups.setdefault(str(r.get("target", "")), []).append(i)
        strata = [groups[k] for k in sorted(groups)]

    diffs = []
    acc_diffs = []
    for _ in range(n_boot):
        if strata:
            idx = []
            for group in strata:
                picks = rng.integers(0, len(group), size=len(group))
                idx.extend(group[p] for p in picks)
        else:
            idx = rng.integers(0, n, size=n).tolist()
        g = [gold[i] for i in idx]
        pa = [pred_a[i] for i in idx]
        pb = [pred_b[i] for i in idx]
        diffs.append(favg(g, pa) - favg(g, pb))
        acc_diffs.append(_accuracy(g, pa) - _accuracy(g, pb))
    return {
        "diff": point,
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "n_boot": n_boot,
        "stratified": bool(strata),
        "accuracy_diff": point_acc,
        "accuracy_ci_low": float(np.percentile(acc_diffs, 2.5)),
        "accuracy_ci_high": float(np.percentile(acc_diffs, 97.5)),
    }


def evaluate_by_target(
    records: list[dict[str, Any]],
    gold_key: str = "stance",
    pred_key: str = "predicted_stance",
    include_neutral: bool = False,
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        if "target" not in rec:
            continue
        groups.setdefault(str(rec.get("target", "")), []).append(rec)
    return {
        target: summarize_predictions(
            rows, gold_key=gold_key, pred_key=pred_key, include_neutral=include_neutral
        )
        for target, rows in sorted(groups.items())
    }


def evaluate_by_group(
    records: list[dict[str, Any]],
    group_key: str,
    gold_key: str = "stance",
    pred_key: str = "predicted_stance",
    include_neutral: bool = False,
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        group = _group_value(rec, group_key)
        if group is None:
            continue
        groups.setdefault(group, []).append(rec)
    return {
        group: summarize_predictions(
            rows, gold_key=gold_key, pred_key=pred_key, include_neutral=include_neutral
        )
        for group, rows in sorted(groups.items())
    }


def _sem16_task_subsets(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Split SemEval records into Task A / Task B by their dataset file name."""
    task_a: list[dict[str, Any]] = []
    task_b: list[dict[str, Any]] = []
    for rec in records:
        ds = str(rec.get("dataset", "")).lower()
        if "testdata-taska" in ds or "taskA" in str(rec.get("dataset", "")):
            task_a.append(rec)
        elif "testdata-taskb" in ds or "taskB" in str(rec.get("dataset", "")):
            task_b.append(rec)
    if not task_a and not task_b:
        return {}
    out: dict[str, list[dict[str, Any]]] = {}
    if task_a:
        out["TaskA"] = task_a
    if task_b:
        out["TaskB"] = task_b
    if task_a and task_b:
        out["A+B"] = task_a + task_b
    return out


def _evaluate_subset(
    rows: list[dict[str, Any]],
    group_key: str | None,
    gold_key: str,
    pred_key: str,
    include_neutral: bool,
) -> dict[str, Any]:
    sub = summarize_predictions(
        rows, gold_key=gold_key, pred_key=pred_key, include_neutral=include_neutral
    )
    by_target = evaluate_by_target(
        rows, gold_key=gold_key, pred_key=pred_key, include_neutral=include_neutral
    )
    if by_target:
        sub["by_target"] = by_target
    if group_key:
        by_group = evaluate_by_group(
            rows, group_key, gold_key=gold_key, pred_key=pred_key,
            include_neutral=include_neutral,
        )
        if by_group:
            sub["by_group"] = by_group
            sub["group_average_rstd"] = sum(
                g.get("rstd", 0.0) for g in by_group.values()
            ) / len(by_group)
        labeled = sum(1 for rec in rows if _group_value(rec, group_key) is not None)
        sub["group_coverage"] = {
            "labeled": labeled,
            "total": len(rows),
            "ratio": labeled / len(rows) if rows else 0.0,
        }
    return sub


def evaluate_records(
    records: list[dict[str, Any]],
    group_key: str | None = None,
    gold_key: str = "stance",
    pred_key: str = "predicted_stance",
    include_neutral: bool = False,
) -> dict[str, Any]:
    result: dict[str, Any] = summarize_predictions(
        records, gold_key=gold_key, pred_key=pred_key, include_neutral=include_neutral
    )
    by_target = evaluate_by_target(
        records, gold_key=gold_key, pred_key=pred_key, include_neutral=include_neutral
    )
    if by_target:
        result["by_target"] = by_target
    subsets = _sem16_task_subsets(records)
    if subsets:
        result["sem16_tasks"] = {
            name: _evaluate_subset(rows, group_key, gold_key, pred_key, include_neutral)
            for name, rows in subsets.items()
        }
    if group_key:
        by_group = evaluate_by_group(
            records, group_key, gold_key=gold_key, pred_key=pred_key,
            include_neutral=include_neutral,
        )
        labeled = sum(1 for rec in records if _group_value(rec, group_key) is not None)
        total = len(records)
        result["group_coverage"] = {
            "labeled": labeled,
            "total": total,
            "ratio": labeled / total if total else 0.0,
        }
        if by_group:
            result["by_group"] = by_group
            result["group_average_rstd"] = sum(
                g.get("rstd", 0.0) for g in by_group.values()
            ) / len(by_group)
    return result
