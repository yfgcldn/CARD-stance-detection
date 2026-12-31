"""Raw dataset layout checks and checksum helpers.

Raw datasets are not redistributed with this repository. Users download them
from their official sources into the configured data root.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

PSTANCE_FILES = [
    "raw_train_bernie.csv",
    "raw_train_biden.csv",
    "raw_train_trump.csv",
    "raw_val_bernie.csv",
    "raw_val_biden.csv",
    "raw_val_trump.csv",
    "raw_test_bernie.csv",
    "raw_test_biden.csv",
    "raw_test_trump.csv",
]
SEMEVAL_DIR = Path("SemEval-2016") / "stance-data-all-annotations" / "data-all-annotations"
SEMEVAL_FILES = [
    "trainingdata-all-annotations.txt",
    "trialdata-all-annotations.txt",
    "testdata-taskA-all-annotations.txt",
    "testdata-taskB-all-annotations.txt",
]
VAST_FILES = [
    "vast_train.csv",
    "vast_dev.csv",
    "vast_test.csv",
    "vast_test-sentswap.csv",
]
EXPECTED_RAW_COUNTS = {
    "PStance/raw_train_bernie.csv": 5056,
    "PStance/raw_train_biden.csv": 5806,
    "PStance/raw_train_trump.csv": 6362,
    "PStance/raw_val_bernie.csv": 634,
    "PStance/raw_val_biden.csv": 745,
    "PStance/raw_val_trump.csv": 814,
    "PStance/raw_test_bernie.csv": 635,
    "PStance/raw_test_biden.csv": 745,
    "PStance/raw_test_trump.csv": 777,
    "SemEval-2016/stance-data-all-annotations/data-all-annotations/trainingdata-all-annotations.txt": 2814,
    "SemEval-2016/stance-data-all-annotations/data-all-annotations/trialdata-all-annotations.txt": 100,
    "SemEval-2016/stance-data-all-annotations/data-all-annotations/testdata-taskA-all-annotations.txt": 1249,
    "SemEval-2016/stance-data-all-annotations/data-all-annotations/testdata-taskB-all-annotations.txt": 707,
    "VAST/vast_train.csv": 13477,
    "VAST/vast_dev.csv": 2062,
    "VAST/vast_test.csv": 3006,
    "VAST/vast_test-sentswap.csv": 932,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _count_rows(path: Path) -> int:
    if path.suffix.lower() == ".csv":
        return len(pd.read_csv(path))
    return len(pd.read_csv(path, sep="\t"))


def expected_raw_files() -> dict[str, list[Path]]:
    return {
        "pstance": [Path("PStance") / name for name in PSTANCE_FILES],
        "semeval": [SEMEVAL_DIR / name for name in SEMEVAL_FILES],
        "vast": [Path("VAST") / name for name in VAST_FILES],
    }


def verify_raw(data_root: str | Path, max_rows: int | None = None) -> dict[str, Any]:
    """Verify expected raw files exist and have readable rows."""
    raw_root = Path(data_root) / "raw"
    report: dict[str, Any] = {"data_root": str(data_root), "datasets": {}, "ok": True}
    for name, rels in expected_raw_files().items():
        items = []
        for rel in rels:
            path = raw_root / rel
            item: dict[str, Any] = {
                "path": str(rel),
                "exists": path.exists(),
            }
            if path.exists():
                try:
                    if path.suffix.lower() == ".csv":
                        df = pd.read_csv(path)
                    else:
                        df = pd.read_csv(path, sep="\t", encoding="utf-8", encoding_errors="ignore")
                    item["rows"] = int(len(df))
                    if path.name == "vast_train.csv":
                        # Paper App B: the raw file has 11 rows whose post is the
                        # Excel error value "#NAME?"; they are excluded from the
                        # complexity reference pool (13,477 -> 13,466 rows).
                        raw_df = pd.read_csv(path, dtype=str, keep_default_na=False)
                        text_cols = [c for c in ("post", "text", "text_s") if c in raw_df.columns] or list(raw_df.columns)
                        bad = raw_df[text_cols].apply(
                            lambda col: col.astype(str).str.contains("#NAME?", regex=False)
                        ).any(axis=1)
                        item["name_error_rows"] = int(bad.sum())
                        item["expected_name_error_rows"] = 11
                        item["cleaned_rows"] = int(len(raw_df) - int(bad.sum()))
                        item["expected_cleaned_rows"] = 13466
                        item["cleaned_rows_match"] = (
                            item["name_error_rows"] == 11 and item["cleaned_rows"] == 13466
                        )
                        if not item["cleaned_rows_match"]:
                            report["ok"] = False
                    expected = EXPECTED_RAW_COUNTS.get(Path(rel).as_posix())
                    if expected is not None:
                        item["expected_rows"] = expected
                        item["rows_match"] = int(len(df)) == expected
                        if int(len(df)) != expected:
                            report["ok"] = False
                    if max_rows is not None:
                        item["sample_preview_rows"] = int(min(len(df), max_rows))
                except Exception as exc:  # noqa: BLE001
                    item["error"] = str(exc)
                    report["ok"] = False
            else:
                report["ok"] = False
            items.append(item)
        report["datasets"][name] = items
    return report
