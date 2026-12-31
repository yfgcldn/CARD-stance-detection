"""Helpers for loading labeled CARD TSV files and JSONL records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import pandas as pd


def read_tsv(path: str | Path, limit: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    if limit is not None:
        df = df.head(limit)
    return df


def read_jsonl(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
            if limit is not None and len(records) >= limit:
                break
    return records


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def iter_tsv(path: str | Path) -> Iterator[dict[str, Any]]:
    df = pd.read_csv(path, sep="\t")
    yield from df.to_dict("records")


def load_labeled_split(data_root: str | Path, split: str = "train") -> pd.DataFrame:
    """Load train_full_labeled.tsv or test_full_labeled.tsv from a data root."""
    name = "train_full_labeled.tsv" if split == "train" else "test_full_labeled.tsv"
    return read_tsv(Path(data_root) / name)
