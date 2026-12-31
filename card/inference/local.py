"""Local/GPU inference and response sampling."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..api import extract_json_object
from ..config import Settings
from ..data.loader import read_jsonl, write_jsonl


class LocalQwenGenerator:
    """Thin wrapper around a local Hugging Face causal LM."""

    def __init__(self, model_path: str | Path, max_new_tokens: int = 1024) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - GPU-only path
            raise RuntimeError("transformers and torch are required for local inference") from exc

        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        )

    def generate(
        self,
        prompt: str | list[dict[str, str]],
        temperature: float | None = 0.0,
        top_p: float | None = 0.95,
        enable_thinking: bool = False,
    ) -> str:
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        do_sample = temperature is not None and temperature > 0
        gen_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": do_sample,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            if top_p is not None:
                gen_kwargs["top_p"] = top_p
        with self.torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        generated = outputs[0][inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()


def _parse_stance_response(raw: str) -> tuple[str, str]:
    valid_stances = {"Favor", "Against", "Neutral"}
    try:
        obj = extract_json_object(raw)
        reasoning = str(obj.get("Reasoning", obj.get("reasoning", ""))).strip()
        stance = str(obj.get("Stance", obj.get("stance", ""))).strip()
        mapping = {"favor": "Favor", "against": "Against", "neutral": "Neutral"}
        stance = mapping.get(stance.lower(), stance)
        if stance not in valid_stances:
            raise ValueError(f"Invalid stance label: {stance!r}")
        return reasoning, stance
    except Exception:  # noqa: BLE001
        reasoning_match = re.search(r'"Reasoning"\s*:\s*"(.*?)"', raw, re.S)
        stance_match = re.search(r'"Stance"\s*:\s*"(Favor|Against|Neutral)"', raw)
        if reasoning_match and stance_match:
            mapping = {"favor": "Favor", "against": "Against", "neutral": "Neutral"}
            return reasoning_match.group(1), mapping[stance_match.group(1).lower()]
        raise


def sample_responses_local(
    settings: Settings,
    input_path: str | Path,
    output_path: str | Path,
    model_path: str | Path,
    n_samples: int = 3,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Sample rationale-first responses using a local Qwen3-8B model."""
    records = read_jsonl(input_path)
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")
    if limit is not None:
        records = records[:limit]
    if not records:
        raise ValueError(f"No input records found in {input_path}")
    if n_samples <= 0:
        raise ValueError("n_samples must be a positive integer")
    generator = LocalQwenGenerator(
        model_path, max_new_tokens=settings.sample_max_tokens
    )
    prompt_root = settings.prompts_dir / "stance"
    system = (prompt_root / "rationale_system.txt").read_text(encoding="utf-8")
    user_template = (prompt_root / "rationale_user.txt").read_text(encoding="utf-8")
    outputs: list[dict[str, Any]] = []
    for rec in records:
        text = str(rec.get("text", ""))
        target = str(rec.get("target", ""))
        values = {"text": text, "target": target}
        base_user = re.sub(
            r"\{(text|target)\}",
            lambda match: values[match.group(1)],
            user_template,
        )
        for k in range(n_samples):
            reasoning, predicted, last_err = "", "", None
            try:
                for _attempt in range(3):
                    raw = generator.generate(
                        [{"role": "system", "content": system}, {"role": "user", "content": base_user}],
                        temperature=settings.sample_temperature,
                        top_p=settings.sample_top_p,
                        enable_thinking=settings.sample_enable_thinking,
                    )
                    try:
                        reasoning, predicted = _parse_stance_response(raw)
                        if reasoning and predicted:
                            break
                        last_err = ValueError("empty reasoning or stance")
                    except Exception as exc:  # noqa: BLE001
                        last_err = exc
                        reasoning, predicted = "", ""
            except Exception as exc:  # noqa: BLE001 - generation error for this draw
                last_err = exc
                reasoning, predicted = "", ""
            if not reasoning or not predicted:
                # Record the failed draw and keep working on the remaining ones.
                failed = dict(rec)
                failed.update({
                    "sample_id": rec.get("sample_id", rec.get("ID", "")),
                    "response_id": f"{rec.get('sample_id', rec.get('ID', ''))}-r{k}",
                    "sample_index": k,
                    "error": f"Could not parse stance response after retries: {last_err}",
                    "source_type": rec.get("source_type", "train"),
                })
                outputs.append(failed)
                continue
            row = dict(rec)
            row.update({
                "sample_id": rec.get("sample_id", rec.get("ID", "")),
                "response_id": f"{rec.get('sample_id', rec.get('ID', ''))}-r{k}",
                "sample_index": k,
                "reasoning_chain": reasoning,
                "predicted_stance": predicted,
                "source_type": rec.get("source_type", "train"),
            })
            outputs.append(row)
    write_jsonl(output_path, outputs)
    return outputs
