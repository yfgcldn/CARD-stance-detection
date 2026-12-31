"""Local/GPU stance prediction on the benchmark test files.

This module implements the evaluation prompt and JSON output parser used for
local Qwen3-8B (+ LoRA adapter) inference. It is intentionally importable
without torch/transformers; those dependencies are loaded only when
``LocalStanceGenerator`` is instantiated.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from ..data.loader import write_jsonl


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise json.JSONDecodeError("No JSON object found", cleaned, 0)
    return json.loads(cleaned[start:end + 1])

INSTRUCTION_COT = (
    "You are an expert in stance detection. \n"
    "Given a text and a target, determine the stance of the text towards the target. \n"
    'The stance should be one of the following: "Favor", "Against", or "Neutral". \n'
    "First, provide a clear and logical reasoning process that explains your analysis. "
    "After reasoning, present the stance label."
)
INPUT_COT = (
    "Text: {text}\nTarget: {target}\n"
    'Output your response in JSON format with keys "Reasoning" and "Stance":\n'
    '{{"Reasoning": "<your reasoning>", "Stance": "<Favor|Against|Neutral>"}}'
)

INSTRUCTION_NOCOT = (
    "You are an expert in stance detection. \n"
    "Given a text and a target, determine the stance of the text towards the target. \n"
    'The stance should be one of the following: "Favor", "Against", or "Neutral". '
)
INPUT_NOCOT = (
    "Text: {text}\nTarget: {target}\n"
    'Output your response in JSON format with keys "Stance":\n'
    '{{"Stance": "<Favor|Against|Neutral>"}}'
)

VALID_STANCES = {"favor": "Favor", "against": "Against", "neutral": "Neutral"}

DATASET_FILE_MAP = {
    "raw_test_bernie.csv": "pstance",
    "raw_test_trump.csv": "pstance",
    "raw_test_biden.csv": "pstance",
    "testdata-taskA-all-annotations.txt": "sem16",
    "testdata-taskB-all-annotations.txt": "sem16",
    "vast_test.csv": "vast",
}


def build_eval_prompt(text: str, target: str, use_cot: bool = True) -> str:
    """Build the single-user-message prompt used for local evaluation."""
    if use_cot:
        return INSTRUCTION_COT + "\n" + INPUT_COT.format(text=text, target=target)
    return INSTRUCTION_NOCOT + "\n" + INPUT_NOCOT.format(text=text, target=target)


def parse_stance_output(raw_text: str, require_reasoning: bool = True) -> dict[str, Any]:
    """Parse a model response into a stance label and optional reasoning.

    Returns a dict with ``json_valid``, ``predicted_stance``, ``reasoning`` and
    ``parse_error``. Invalid outputs keep ``predicted_stance=None`` so that
    downstream metrics count them in the denominator as incorrect predictions.
    """
    result: dict[str, Any] = {
        "json_valid": False,
        "predicted_stance": None,
        "reasoning": None,
        "parse_error": "",
    }
    try:
        data = _extract_json_object(raw_text)
    except Exception as exc:  # noqa: BLE001
        result["parse_error"] = f"JSON decode error: {exc}"
        return result
    if not isinstance(data, dict):
        result["parse_error"] = "JSON is not an object"
        return result
    if "Stance" not in data:
        result["reasoning"] = data.get("Reasoning")
        result["parse_error"] = 'Missing key "Stance"'
        return result
    stance_raw = str(data.get("Stance", "")).strip().lower()
    if stance_raw not in VALID_STANCES:
        result["reasoning"] = data.get("Reasoning")
        result["parse_error"] = f"Invalid Stance: {data.get('Stance')}"
        return result
    stance = VALID_STANCES[stance_raw]
    if "Reasoning" not in data:
        if require_reasoning:
            result["parse_error"] = 'Missing key "Reasoning"'
            return result
        result.update({
            "json_valid": True,
            "predicted_stance": stance,
            "reasoning": "",
        })
        return result
    result.update({
        "json_valid": True,
        "predicted_stance": stance,
        "reasoning": str(data.get("Reasoning", "")).strip(),
    })
    return result


def _read_table(path: str | Path) -> Any:
    import pandas as pd

    path = Path(path)
    if path.suffix.lower() in (".tsv", ".txt"):
        return pd.read_csv(path, sep="\t", engine="python")
    try:
        df = pd.read_csv(path)
    except Exception:  # noqa: BLE001
        df = pd.read_csv(path, sep="\t", engine="python")
    if "text" not in df.columns:
        df = pd.read_csv(path, sep="\t", engine="python")
    return df


def _join_key(df: Any, columns: list[str]) -> Any:
    import pandas as pd

    return pd.Series(list(zip(*(df[c].astype(str) for c in columns))), index=df.index)


def _merge_label_table(df: Any, labels: Any, merge_cols: list[str], label_path: Path) -> Any:
    """Attach labels from a labeled TSV, preferring the (dataset, index) key.

    The released ``test.csv`` and ``test_full_labeled.tsv`` share both an ID
    ordering and a (dataset, index) key.  When the two files are available we
    join on (dataset, index) and verify that IDs and texts agree, so a test
    file rebuilt in a different order can never be silently mislabeled.
    """
    if labels.empty:
        raise ValueError(f"Label TSV has no rows: {label_path}")

    use_di = (
        "dataset" in df.columns and "index" in df.columns
        and "dataset" in labels.columns and "index" in labels.columns
    )
    keys = ["dataset", "index"] if use_di else ["ID"]
    for key in keys:
        if key not in df.columns:
            raise ValueError(
                f"Evaluation input has no '{key}' column to join labels on"
            )
        if key not in labels.columns:
            raise ValueError(f"Label TSV is missing required '{key}' column: {label_path}")

    input_keys = _join_key(df, keys)
    label_keys = _join_key(labels, keys)
    if label_keys.duplicated().any():
        dupes = label_keys[label_keys.duplicated()].tolist()[:5]
        raise ValueError(f"Duplicate keys in label TSV ({keys}): {dupes}")
    if input_keys.duplicated().any():
        dupes = input_keys[input_keys.duplicated()].tolist()[:5]
        raise ValueError(f"Duplicate keys in evaluation input ({keys}): {dupes}")
    if not input_keys.isin(set(label_keys)).any():
        raise ValueError(f"No evaluation rows matched rows in label TSV ({keys}): {label_path}")

    labels_indexed = labels.assign(_join_key=label_keys).set_index("_join_key")
    matched = input_keys.isin(set(label_keys))
    # Consistency checks that catch a mis-ordered or mis-keyed label file.
    if use_di and "ID" in df.columns and "ID" in labels.columns:
        mapped_ids = input_keys.map(labels_indexed["ID"])
        bad = matched & (df["ID"].astype(str) != mapped_ids.astype(str))
        if bad.any():
            raise ValueError(
                "Label TSV IDs disagree with the evaluation input for the same "
                f"(dataset, index): {int(bad.sum())} rows (e.g. "
                f"{df.loc[bad, 'ID'].tolist()[:5]})"
            )
    label_text_col = "tweet" if "tweet" in labels.columns else ("text" if "text" in labels.columns else None)
    if label_text_col and "text" in df.columns:
        mapped_text = input_keys.map(labels_indexed[label_text_col])
        bad = matched & (df["text"].astype(str).str.strip() != mapped_text.astype(str).str.strip())
        if bad.any():
            raise ValueError(
                "Label TSV text disagrees with the evaluation input for the same "
                f"key: {int(bad.sum())} rows (e.g. {df.loc[bad, 'ID'].tolist()[:5] if 'ID' in df.columns else 'n/a'})"
            )

    for col in merge_cols:
        mapping = labels_indexed[col]
        mapped = input_keys.map(mapping)
        if col in df.columns:
            # Fill/override matched rows while preserving existing labels
            # on rows not covered by the label TSV.
            df[col] = mapped.where(mapped.notna(), df[col])
        else:
            df[col] = mapped
    return df


def load_eval_rows(
    input_path: str | Path,
    dataset: str = "pstance",
    label_tsv: str | Path | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load and filter benchmark test rows for local evaluation."""
    df = _read_table(input_path)
    required = {"text", "target", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Evaluation input is missing columns: {sorted(missing)}")
    if "dataset" in df.columns and dataset:
        if dataset in ("pstance", "sem16", "vast"):
            mask = df["dataset"].astype(str).map(DATASET_FILE_MAP).fillna("") == dataset
        else:
            mask = df["dataset"].astype(str) == dataset
        df = df[mask]
    df = df[df["text"].notna() & df["target"].notna()].copy()
    if label_tsv:
        label_path = Path(label_tsv)
        if not label_path.exists():
            raise FileNotFoundError(f"Label TSV not found: {label_path}")
        labels = _read_table(label_path)
        merge_cols = [
            c for c in ("sentiment_result", "sentiment_pred", "density_label")
            if c in labels.columns
        ]
        if not merge_cols:
            raise ValueError(
                "Label TSV has none of the supported label columns: "
                "sentiment_result, sentiment_pred, density_label"
            )
        df = _merge_label_table(df, labels, merge_cols, label_path)
    if "sentiment_result" not in df.columns and "sentiment_pred" in df.columns:
        df = df.rename(columns={"sentiment_pred": "sentiment_result"})
    df = df.reset_index(drop=True)
    if limit is not None:
        df = df.iloc[:max(0, int(limit))].reset_index(drop=True)
    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        try:
            index_val = int(row["index"]) if "index" in df.columns else len(rows)
        except (TypeError, ValueError):
            index_val = len(rows)
        item: dict[str, Any] = {
            "ID": row.get("ID", ""),
            "dataset": row.get("dataset", ""),
            "index": index_val,
            "text": str(row["text"]),
            "target": str(row["target"]),
            "stance": str(row["label"]).strip(),
        }
        for optional in ("sentiment_result", "density_label"):
            if optional in df.columns:
                value = row.get(optional)
                item[optional] = (
                    "" if value is None or str(value).strip().lower() in ("nan", "<na>", "")
                    else str(value)
                )
        rows.append(item)
    return rows


class LocalStanceGenerator:
    """Batched local generation for Qwen3-8B with an optional LoRA adapter."""

    def __init__(
        self,
        model_path: str | Path,
        adapter_path: str | Path | None = None,
        attn_implementation: str | None = None,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - GPU-only path
            raise RuntimeError("torch, transformers and peft are required for local evaluation") from exc

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        kwargs: dict[str, Any] = {
            "torch_dtype": "auto",
            "device_map": "auto",
            "trust_remote_code": True,
        }
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation
        self.model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, str(adapter_path))
        self.model.eval()

    def generate_batch(
        self,
        prompts: list[str],
        max_new_tokens: int = 2048,
        batch_size: int = 32,
        temperature: float | None = None,
        enable_thinking: bool = False,
        progress: bool = False,
    ) -> list[str]:
        outputs: list[str] = []
        with self.torch.inference_mode():
            for start in range(0, len(prompts), batch_size):
                batch = prompts[start:start + batch_size]
                texts = [
                    self.tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                    )
                    for prompt in batch
                ]
                encoded = self.tokenizer(
                    texts, return_tensors="pt", padding=True, truncation=True
                ).to(self.model.device)
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "use_cache": True,
                    "pad_token_id": self.tokenizer.pad_token_id,
                }
                if temperature is not None and temperature > 0:
                    gen_kwargs["do_sample"] = True
                    gen_kwargs["temperature"] = temperature
                else:
                    gen_kwargs["do_sample"] = False
                generated = self.model.generate(**encoded, **gen_kwargs)
                prompt_len = encoded["input_ids"].shape[1]
                for i in range(len(batch)):
                    new_ids = generated[i][prompt_len:]
                    outputs.append(
                        self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
                    )
                if progress:
                    done = min(start + batch_size, len(prompts))
                    print(f"[predict-local] {done}/{len(prompts)}", file=sys.stderr, flush=True)
        return outputs


def predict_local(
    generator: Any,
    rows: list[dict[str, Any]],
    output_path: str | Path,
    max_new_tokens: int = 2048,
    batch_size: int = 32,
    temperature: float | None = None,
    use_cot: bool = True,
    progress: bool = False,
) -> list[dict[str, Any]]:
    """Run local generation over rows and write prediction JSONL."""
    prompts = [build_eval_prompt(r["text"], r["target"], use_cot=use_cot) for r in rows]
    raw_outputs = generator.generate_batch(
        prompts,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        temperature=temperature,
        progress=progress,
    )
    if len(raw_outputs) != len(rows):
        raise ValueError(
            f"Generator returned {len(raw_outputs)} outputs for {len(rows)} inputs"
        )
    predictions: list[dict[str, Any]] = []
    for row, raw in zip(rows, raw_outputs):
        parsed = parse_stance_output(raw, require_reasoning=use_cot)
        item = dict(row)
        item.update({
            "raw_output": raw,
            "json_valid": parsed["json_valid"],
            "parse_error": parsed["parse_error"],
            "predicted_stance": parsed["predicted_stance"],
            "reasoning": parsed["reasoning"],
        })
        predictions.append(item)
    write_jsonl(output_path, predictions)
    return predictions
