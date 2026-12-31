"""Build unified stance-test records from the three raw datasets."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pandas as pd

LABEL_MAPPING = {
    0: "Against",
    1: "Favor",
    2: "Neutral",
    "Against": "Against",
    "Favor": "Favor",
    "None": "Neutral",
    "Neutral": "Neutral",
    "AGAINST": "Against",
    "FAVOR": "Favor",
    "NONE": "Neutral",
    "NEUTRAL": "Neutral",
}

# The order must match the released data/eval/test.csv (bernie, trump, biden) so
# that row IDs stay aligned with test_full_labeled.tsv.
PSTANCE_TESTS = ["raw_test_bernie.csv", "raw_test_trump.csv", "raw_test_biden.csv"]
SEMEVAL_TESTS = [
    "testdata-taskA-all-annotations.txt",
    "testdata-taskB-all-annotations.txt",
]


def _label(value: Any) -> str:
    if isinstance(value, str):
        value = value.strip()
    if value in LABEL_MAPPING:
        return LABEL_MAPPING[value]
    if isinstance(value, str) and value.lower() in ("favor", "against", "neutral", "none"):
        return {"favor": "Favor", "against": "Against", "neutral": "Neutral", "none": "Neutral"}[value.lower()]
    raise ValueError(f"Unsupported stance label: {value!r}")


def build_unified_test(
    data_root: str | Path,
    with_complexity: bool = False,
    complexity_threshold: float | None = None,
) -> list[dict[str, Any]]:
    raw = Path(data_root) / "raw"
    sem_dir = raw / "SemEval-2016" / "stance-data-all-annotations" / "data-all-annotations"
    test_paths = (
        [raw / "PStance" / name for name in PSTANCE_TESTS]
        + [sem_dir / name for name in SEMEVAL_TESTS]
        + [raw / "VAST" / "vast_test.csv"]
    )
    missing = [str(path) for path in test_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing raw test file(s) required by build-test: " + ", ".join(missing)
        )
    records: list[dict[str, Any]] = []
    row_id = 0

    for name in PSTANCE_TESTS:
        path = raw / "PStance" / name
        df = pd.read_csv(path)
        for idx, row in df.iterrows():
            row_id += 1
            records.append({
                "ID": row_id, "dataset": name, "index": idx,
                "text": str(row["Tweet"]), "target": str(row["Target"]),
                "label": _label(row["Stance"]),
            })

    for name in SEMEVAL_TESTS:
        path = sem_dir / name
        df = pd.read_csv(path, sep="\t", encoding="utf-8", encoding_errors="ignore")
        for idx, row in df.iterrows():
            row_id += 1
            records.append({
                "ID": row_id, "dataset": name, "index": idx,
                "text": str(row["Tweet"]), "target": str(row["Target"]),
                "label": _label(row["Stance"]),
            })

    vast_path = raw / "VAST" / "vast_test.csv"
    df = pd.read_csv(vast_path)
    for idx, row in df.iterrows():
        row_id += 1
        records.append({
            "ID": row_id, "dataset": "vast_test.csv", "index": idx,
            "text": str(row["post"]), "target": str(row["new_topic"]),
            "label": _label(row["label"]),
        })
    if not records:
        raise ValueError(f"No test records found under {raw}")
    if with_complexity:
        from .complexity import score_text

        failures = 0
        for rec in records:
            try:
                scored = score_text(rec["text"], threshold=complexity_threshold)
                rec["density_score"] = scored["score"]
                rec["density_label"] = scored["group"]
            except Exception:  # noqa: BLE001
                failures += 1
                rec["density_score"] = ""
                rec["density_label"] = ""
        if failures:
            message = (
                f"Complexity scoring failed for {failures}/{len(records)} "
                "test records"
            )
            if failures == len(records):
                raise ValueError(message + "; aborting build-test")
            warnings.warn(message, RuntimeWarning, stacklevel=2)
    return records


def save_unified_test(
    data_root: str | Path,
    output_path: str | Path,
    with_complexity: bool = False,
    complexity_threshold: float | None = None,
) -> int:
    records = build_unified_test(
        data_root,
        with_complexity=with_complexity,
        complexity_threshold=complexity_threshold,
    )
    if not records:
        raise ValueError("build-test produced no records")
    df = pd.DataFrame(records)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, sep="\t", index=False)
    return len(df)
