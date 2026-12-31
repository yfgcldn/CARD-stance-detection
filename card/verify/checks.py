"""Local verification for raw data and complexity scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..data.complexity import COMPLEXITY_THRESHOLD, score_text
from ..data.loader import read_tsv
from ..data.raw import verify_raw


def _raw_pstance_sample(data_root: Path, sample: int) -> list[str]:
    """Fallback complexity sample taken from raw P-Stance training files."""
    import pandas as pd

    root = data_root / "raw" / "PStance"
    texts: list[str] = []
    for name in ("raw_train_bernie.csv", "raw_train_biden.csv", "raw_train_trump.csv"):
        path = root / name
        if not path.exists():
            continue
        df = pd.read_csv(path)
        for value in df["Tweet"].tolist():
            texts.append(str(value))
            if len(texts) >= sample:
                return texts
    return texts


def verify_data(data_root: str | Path, sample: int = 3) -> dict[str, Any]:
    data_root = Path(data_root)
    report: dict[str, Any] = {
        "raw": verify_raw(data_root),
        "complexity": {},
        "fixed_threshold": COMPLEXITY_THRESHOLD,
        "ok": True,
    }
    train_tsv = data_root / "train_full_labeled.tsv"
    rows: list[dict[str, Any]] = []
    if train_tsv.exists():
        df = read_tsv(train_tsv, limit=sample)
        for rec in df.to_dict("records"):
            text = rec.get("tweet", rec.get("text", ""))
            try:
                result = score_text(str(text))
                rows.append({
                    "ID": rec.get("ID"),
                    "score": result["score"],
                    "group": result["group"],
                })
            except Exception as exc:  # noqa: BLE001
                report["ok"] = False
                rows.append({"ID": rec.get("ID"), "error": str(exc)})
        report["complexity"]["source"] = "train_full_labeled.tsv"
    else:
        texts = _raw_pstance_sample(data_root, sample)
        for i, text in enumerate(texts, 1):
            try:
                result = score_text(text)
                rows.append({
                    "ID": f"raw_train:{i}",
                    "score": result["score"],
                    "group": result["group"],
                })
            except Exception as exc:  # noqa: BLE001
                report["ok"] = False
                rows.append({"ID": f"raw_train:{i}", "error": str(exc)})
        report["complexity"]["source"] = "raw P-Stance train sample"
        if not texts:
            report["complexity"]["note"] = "no raw P-Stance training files found; complexity check skipped"
    report["complexity"]["train_sample"] = rows
    if not report["raw"]["ok"]:
        report["ok"] = False
    return report
