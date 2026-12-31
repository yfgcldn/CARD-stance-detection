"""Sampling and lightweight data-preparation helpers for raw datasets."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from .complexity import COMPLEXITY_THRESHOLD, score_text
from .labels import normalize_stance
from .loader import read_jsonl, write_jsonl

SEMEVAL_TRAIN_FILES = (
    "trainingdata-all-annotations.txt",
    "trialdata-all-annotations.txt",
)
SEMEVAL_DIR = Path("SemEval-2016") / "stance-data-all-annotations" / "data-all-annotations"


def _stance(value: Any) -> str:
    return normalize_stance(value)


def _load_pstance_files(paths: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        df = pd.read_csv(path)
        for idx, row in df.iterrows():
            records.append({
                "ID": f"{path.stem}:{idx}",
                "dataset": path.name,
                "index": int(idx),
                "text": str(row["Tweet"]),
                "target": str(row["Target"]),
                "stance": _stance(row["Stance"]),
            })
    return records


def load_pstance_training(data_root: str | Path, include_dev: bool = True) -> list[dict[str, Any]]:
    """Load the P-Stance official training split (and development posts).

    The paper combines 17,224 training posts with 2,193 development posts
    (19,417 records).  ``include_dev=True`` reads both ``raw_train_*`` and
    ``raw_val_*`` files in the same bernie/biden/trump order.
    """
    root = Path(data_root) / "raw" / "PStance"
    names = ("bernie", "biden", "trump")
    files = [root / f"raw_train_{name}.csv" for name in names]
    if include_dev:
        files += [root / f"raw_val_{name}.csv" for name in names]
    missing = [str(path) for path in files if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing P-Stance training file(s): " + ", ".join(missing)
        )
    return _load_pstance_files(files)


def load_semeval_training(data_root: str | Path) -> list[dict[str, Any]]:
    """Load the SemEval-2016 Task A training and trial files (2,914 items)."""
    root = Path(data_root) / "raw" / SEMEVAL_DIR
    files = [root / name for name in SEMEVAL_TRAIN_FILES]
    missing = [str(path) for path in files if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing SemEval-2016 training file(s): " + ", ".join(missing)
        )
    records: list[dict[str, Any]] = []
    for path in files:
        df = pd.read_csv(path, sep="\t", encoding="utf-8", encoding_errors="ignore")
        for idx, row in df.iterrows():
            records.append({
                "ID": f"{path.stem}:{idx}",
                "dataset": path.name,
                "index": int(idx),
                "text": str(row["Tweet"]),
                "target": str(row["Target"]),
                "stance": _stance(row["Stance"]),
            })
    return records


def load_benchmark_training(data_root: str | Path, benchmark: str = "pstance") -> list[dict[str, Any]]:
    bench = (benchmark or "pstance").strip().lower()
    if bench == "pstance":
        return load_pstance_training(data_root)
    if bench == "sem16":
        return load_semeval_training(data_root)
    raise ValueError(f"Unsupported benchmark for prepare-data: {benchmark!r}")


def prepare_lightweight_sample(
    data_root: str | Path,
    n_records: int | None = None,
    seed: int = 20261230,
    benchmark: str = "pstance",
    complexity_threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Sample raw training records, score complexity and assign edit slots.

    ``edit_type`` is set to ``both``: the rewrite stage expands each record
    into its sentiment rewrite directions and one complexity rewrite
    direction (matching the paper's data-construction pools).  ``n_records``
    defaults to the full training pool of the benchmark.
    """
    if n_records is not None and n_records <= 0:
        raise ValueError("n_records must be a positive integer")
    pool = load_benchmark_training(data_root, benchmark)
    if not pool:
        raise ValueError(f"No raw training records found for benchmark {benchmark!r} under {data_root}")
    rng = random.Random(seed)
    count = len(pool) if n_records is None else min(int(n_records), len(pool))
    chosen = rng.sample(pool, count)
    threshold = COMPLEXITY_THRESHOLD if complexity_threshold is None else float(complexity_threshold)
    out: list[dict[str, Any]] = []
    for i, rec in enumerate(chosen, 1):
        text = rec["text"]
        score = score_text(text, threshold=threshold)["score"]
        label = "low" if score <= threshold else "high"
        item = dict(rec)
        item.update({
            "sample_id": f"S{i:03d}",
            "complexity_score": score,
            "complexity_label": label,
            "edit_type": "both",
            "sentiment": "",
            "source_type": "train",
        })
        out.append(item)
    return out


def compose_audit_inputs(
    prepared_path: str | Path,
    rewrites_path: str | Path,
    output_path: str | Path,
) -> list[dict[str, Any]]:
    """Combine original posts and all retained rewrites into audit input records.

    A rewrite row matches an original post through ``original_sample_id`` (set
    by the rewrite stage); rows without that field fall back to ``sample_id``.
    Multiple retained rewrites per original post are supported.
    """
    prepared = read_jsonl(prepared_path)
    if not prepared:
        raise ValueError(f"No prepared records found in {prepared_path}")
    rewrite_rows = read_jsonl(rewrites_path)
    if not rewrite_rows:
        raise ValueError(f"No rewrite records found in {rewrites_path}")
    rewrites: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_ids: set[str] = set()
    for row in rewrite_rows:
        sid = str(row.get("sample_id"))
        if sid in seen_ids:
            raise ValueError(f"Duplicate sample_id in rewrite file: {sid}")
        seen_ids.add(sid)
        base = str(row.get("original_sample_id") or sid)
        rewrites[base].append(row)
    matched = sum(1 for rec in prepared if str(rec.get("sample_id", "")) in rewrites)
    if matched == 0:
        raise ValueError(
            "No rewrite sample_id matched the prepared records; check prepared/rewrite inputs"
        )
    records: list[dict[str, Any]] = []
    retained = 0
    used_ids: set[str] = set()
    for rec in prepared:
        sid = str(rec.get("sample_id", ""))
        used_ids.add(sid)
        origin = {
            "sample_id": sid,
            "ID": rec.get("ID"),
            "text": rec.get("text", ""),
            "target": rec.get("target", ""),
            "stance": rec.get("stance", rec.get("gold_stance", "")),
            "sentiment": rec.get("sentiment_pred") or rec.get("sentiment") or "",
            "source_type": "train",
        }
        records.append(origin)
        for rw in rewrites.get(sid, []):
            if not rw.get("rule_pass") or not rw.get("rewritten_text"):
                continue
            retained += 1
            edit_type = str(rw.get("edit_type", "emotion"))
            source_type = "density" if edit_type == "complexity" else "emotion"
            rw_sid = str(rw.get("sample_id") or f"{sid}-rw")
            if rw_sid in used_ids:
                n = 2
                while f"{sid}-rw{n}" in used_ids:
                    n += 1
                rw_sid = f"{sid}-rw{n}"
            used_ids.add(rw_sid)
            records.append({
                "sample_id": rw_sid,
                "original_sample_id": sid,
                "ID": rec.get("ID"),
                "text": rw.get("rewritten_text", ""),
                "original_text": rec.get("text", ""),
                "target": rec.get("target", ""),
                "stance": rec.get("stance", rec.get("gold_stance", "")),
                "sentiment": rec.get("sentiment_pred") or rec.get("sentiment") or "",
                "source_type": source_type,
                "edit_type": edit_type,
                "direction": rw.get("direction", ""),
            })
    if retained == 0:
        raise ValueError(
            "No rewrite records passed filtering; audit inputs would contain originals only"
        )
    write_jsonl(output_path, records)
    return records
