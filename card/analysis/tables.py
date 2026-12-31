"""Small table/figure helpers used by the analysis stage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..data.complexity import score_text
from ..eval.metrics import evaluate_records

_METRIC_FIELDS = [
    "n", "accuracy", "favg", "rstd",
    "fpr_favor", "fpr_against", "fpr_neither",
]


def _write_metric_csv(path: Path, key_name: str, rows: dict[str, dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(",".join([key_name] + _METRIC_FIELDS) + "\n")
        for name, row in rows.items():
            fh.write(",".join([str(name)] + [str(row.get(f, "")) for f in _METRIC_FIELDS]) + "\n")


def write_summary(
    records: list[dict[str, Any]],
    out_dir: str | Path,
    system_name: str = "system",
    group_key: str | None = None,
    include_neutral: bool = False,
    auto_group_keys: tuple[str, ...] = ("sentiment_result", "density_label"),
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = evaluate_records(
        records, group_key=group_key, include_neutral=include_neutral
    )
    if group_key is None and auto_group_keys:
        grouped: dict[str, Any] = {}
        for key in auto_group_keys:
            if not any(
                r.get(key) not in (None, "") and str(r.get(key)).strip().lower() not in ("nan", "<na>")
                for r in records
            ):
                continue
            sub = evaluate_records(
                records, group_key=key, include_neutral=include_neutral
            )
            if "by_group" in sub:
                grouped[key] = {
                    "by_group": sub["by_group"],
                    "group_average_rstd": sub.get("group_average_rstd", 0.0),
                    "group_coverage": sub.get("group_coverage"),
                }
        if grouped:
            summary["grouped_by"] = grouped

    payload = {"system": system_name, **summary}
    summary_path = out_dir / "metrics_summary.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    csv_path = out_dir / "metrics_summary.csv"
    with open(csv_path, "w", encoding="utf-8") as fh:
        fh.write(",".join(["system"] + _METRIC_FIELDS) + "\n")
        fh.write(",".join(
            [system_name] + [str(payload.get(k, "")) for k in _METRIC_FIELDS]
        ) + "\n")

    extra_paths: dict[str, str] = {}
    if "by_target" in summary:
        path = out_dir / "per_target_metrics.csv"
        _write_metric_csv(path, "target", summary["by_target"])
        extra_paths["per_target_csv"] = str(path)
    if "by_group" in summary:
        path = out_dir / "group_metrics.csv"
        _write_metric_csv(path, "group", summary["by_group"])
        extra_paths["group_csv"] = str(path)
    for key, sub in (summary.get("grouped_by") or {}).items():
        path = out_dir / f"group_metrics_{key}.csv"
        _write_metric_csv(path, "group", sub["by_group"])
        extra_paths[f"group_csv_{key}"] = str(path)
    return {"summary_path": str(summary_path), "csv_path": str(csv_path), **extra_paths, **summary}


def plot_complexity_scores(
    texts: list[str],
    out_path: str | Path,
) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scores = []
    for text in texts:
        try:
            scores.append(score_text(text)["score"])
        except Exception:  # noqa: BLE001
            continue
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 3.25))
    if scores:
        arr = np.asarray(scores, dtype=float)
        if len(arr) > 1 and np.std(arr) > 0:
            xs = np.linspace(max(0.0, arr.min() - 0.1), min(1.0, arr.max() + 0.1), 200)
            bw = max(0.03, 0.9 * min(np.std(arr), 0.2) * len(arr) ** (-0.2))
            kernel = np.exp(-0.5 * ((xs[:, None] - arr[None, :]) / bw) ** 2).sum(axis=1)
            density = kernel / (len(arr) * bw * np.sqrt(2 * np.pi))
            ax.plot(xs, density, color="black")
        ax.axvline(float(np.median(arr)), color="gray", linestyle="--", label="median")
    ax.set_xlabel("Textual complexity score")
    ax.set_ylabel("Density")
    ax.set_xlim(0.0, 1.0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)
