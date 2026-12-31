"""Reference complexity pool and threshold derivation (paper Section 3.1, App B).

The pool contains 19,417 P-Stance records (train + dev), 2,914 SemEval-2016
Task A records (training + trial) and 15,528 VAST records (train + dev, after
excluding the 11 ``#NAME?`` training rows).  The pooled median over the 37,859
records is the complexity cutoff; the paper notes the implemented cutoff is
0.536476212 (equality belongs to ``low``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .complexity import COMPLEXITY_THRESHOLD, score_text

PSTANCE_POOL_FILES = [
    f"raw_{split}_{name}.csv"
    for split in ("train", "val")
    for name in ("bernie", "biden", "trump")
]
SEMEVAL_POOL_FILES = (
    "trainingdata-all-annotations.txt",
    "trialdata-all-annotations.txt",
)
SEMEVAL_DIR = Path("SemEval-2016") / "stance-data-all-annotations" / "data-all-annotations"
VAST_NAME_ERROR = "#NAME?"


def _clean_vast(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the VAST rows whose text fields contain the Excel error value #NAME?.

    Only the text columns are inspected; the ``author`` column also contains
    #NAME? in unrelated rows, which the paper keeps.
    """
    cols = [c for c in ("post", "text", "text_s") if c in df.columns] or list(df.columns)
    mask = df[cols].apply(lambda col: col.astype(str).str.contains(VAST_NAME_ERROR, regex=False)).any(axis=1)
    return df[~mask].copy()


def load_reference_texts(data_root: str | Path) -> dict[str, list[str]]:
    """Return the reference-pool texts per corpus (pstance / semeval / vast)."""
    root = Path(data_root)
    pstance_dir = root / "raw" / "PStance"
    missing = [str(pstance_dir / name) for name in PSTANCE_POOL_FILES if not (pstance_dir / name).exists()]
    if missing:
        raise FileNotFoundError("Missing P-Stance file(s): " + ", ".join(missing))
    pstance: list[str] = []
    for name in PSTANCE_POOL_FILES:
        df = pd.read_csv(pstance_dir / name)
        pstance.extend(str(text) for text in df["Tweet"].tolist())

    sem_dir = root / "raw" / SEMEVAL_DIR
    missing = [str(sem_dir / name) for name in SEMEVAL_POOL_FILES if not (sem_dir / name).exists()]
    if missing:
        raise FileNotFoundError("Missing SemEval-2016 file(s): " + ", ".join(missing))
    semeval: list[str] = []
    for name in SEMEVAL_POOL_FILES:
        df = pd.read_csv(sem_dir / name, sep="\t", encoding="utf-8", encoding_errors="ignore")
        semeval.extend(str(text) for text in df["Tweet"].tolist())

    vast_dir = root / "raw" / "VAST"
    train_path = vast_dir / "vast_train.csv"
    dev_path = vast_dir / "vast_dev.csv"
    missing = [str(p) for p in (train_path, dev_path) if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing VAST file(s): " + ", ".join(missing))
    vast_train = pd.read_csv(train_path, dtype=str, keep_default_na=False)
    vast_dev = pd.read_csv(dev_path, dtype=str, keep_default_na=False)
    vast_texts = list(_clean_vast(vast_train)["post"].astype(str)) + list(vast_dev["post"].astype(str))

    return {"pstance": pstance, "semeval": semeval, "vast": vast_texts}


def compute_reference_threshold(
    data_root: str | Path,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Score the 37,859-record reference pool and compare its median cutoff."""
    texts_by_corpus = load_reference_texts(data_root)
    cutoff = COMPLEXITY_THRESHOLD if threshold is None else float(threshold)
    per_corpus: dict[str, list[float]] = {}
    for corpus, texts in texts_by_corpus.items():
        scores = []
        for text in texts:
            try:
                scores.append(float(score_text(text)["score"]))
            except Exception:  # noqa: BLE001
                continue
        per_corpus[corpus] = scores
    all_scores = np.asarray([s for scores in per_corpus.values() for s in scores], dtype=float)
    if all_scores.size == 0:
        raise ValueError(f"No reference texts could be scored under {data_root}")
    low = int((all_scores <= cutoff).sum())
    return {
        "counts": {k: len(v) for k, v in texts_by_corpus.items()},
        "scored_counts": {k: len(v) for k, v in per_corpus.items()},
        "total": int(all_scores.size),
        "median": float(np.median(all_scores)),
        "configured_threshold": cutoff,
        "implemented_threshold": COMPLEXITY_THRESHOLD,
        "group_counts": {"low": low, "high": int(all_scores.size - low)},
        "corpus_medians": {k: (float(np.median(v)) if v else None) for k, v in per_corpus.items()},
    }
