"""Build SFT/DPO JSON datasets and LLaMA-Factory dataset registries."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..data.labels import normalize_stance

INSTRUCTION_TEMPLATE = (
    "You are an expert in stance detection. \n"
    "Given a text and a target, determine the stance of the text towards the target. \n"
    'The stance should be one of the following: "Favor", "Against", or "Neutral". \n'
    "First, provide a clear and logical reasoning process that explains your analysis. "
    "After reasoning, present the stance label."
)


def _make_input(text: str, target: str) -> str:
    return f"Text: {text}\nTarget: {target}"


def _make_response(reasoning: str, stance: str) -> str:
    return json.dumps({"Reasoning": reasoning, "Stance": stance}, ensure_ascii=False)


def _write_json(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(records, fh, ensure_ascii=False, indent=2)


def _merged_dataset_info(registry: Path, new_info: dict[str, Any]) -> dict[str, Any]:
    """Merge new registry entries into an existing dataset_info.json."""
    existing: dict[str, Any] = {}
    if registry.exists():
        text = registry.read_text(encoding="utf-8")
        if text.strip():
            try:
                loaded = json.loads(text)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"Existing dataset_info.json is invalid: {registry}") from exc
            if not isinstance(loaded, dict):
                raise ValueError(f"Existing dataset_info.json must be a JSON object: {registry}")
            existing = loaded
    merged = dict(existing)
    merged.update(new_info)
    return merged


def record_key(record: dict[str, Any]) -> str:
    return str(record.get("response_id") or record.get("sample_id") or record.get("ID", ""))


def _norm_label(value: Any) -> str:
    return normalize_stance(value)


def final_answer(record: dict[str, Any]) -> str:
    status = str(record.get("whether_revised", "")).strip()
    if status == "Completed":
        if not str(record.get("revision_result", "")).strip():
            return ""
        return _norm_label(record.get("new_answer", ""))
    if status == "No Need":
        return _norm_label(record.get("predicted_stance", ""))
    return ""


def build_from_records(
    records: list[dict[str, Any]],
    out_dir: str | Path,
    benchmark: str = "pstance",
) -> dict[str, Any]:
    """Build SFT and DPO files from audited/ablation-style records.

    Only records with status ``No Need`` (accepted without revision) or
    ``Completed`` (successfully repaired) enter SFT and DPO; failed or
    unparseable records are excluded.  Following the paper and the original
    builder, no additional gold-equality filter is applied to repaired records.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    excluded: list[dict[str, Any]] = []

    for rec in records:
        key = record_key(rec)
        gold = _norm_label(rec.get("stance", rec.get("gold_stance", rec.get("label", ""))))
        status = str(rec.get("whether_revised", "")).strip()
        answer = final_answer(rec)
        if status == "Completed":
            mismatch = not str(rec.get("revision_result", "")).strip() or not answer
        elif status == "No Need":
            mismatch = not answer or ("audit_pass" in rec and rec.get("audit_pass") is False)
        else:
            mismatch = True
        if mismatch:
            excluded.append({
                "response_id": key,
                "sample_id": rec.get("sample_id", ""),
                "gold_stance": gold,
                "final_answer": answer,
                "status": status,
                "reason": "status_not_accepted_or_missing",
            })
            continue
        source = str(rec.get("source_type", rec.get("source", "train")))
        grouped[source].append(rec)

    dataset_info: dict[str, dict[str, Any]] = {}
    counts: dict[str, Any] = {"sft": {}, "dpo": {}, "excluded": len(excluded)}

    for source, rows in sorted(grouped.items()):
        sft_data: list[dict[str, Any]] = []
        for rec in rows:
            reasoning = rec.get("reasoning_chain", "")
            predicted = rec.get("predicted_stance", "")
            status = str(rec.get("whether_revised", "No Need"))
            if status == "Completed":
                if not rec.get("revision_result"):
                    continue
                reasoning = rec.get("revision_result", reasoning)
                predicted = rec.get("new_answer", predicted)
            elif status != "No Need" and not rec.get("audit_pass"):
                continue
            if reasoning and predicted:
                sft_data.append({
                    "instruction": INSTRUCTION_TEMPLATE,
                    "input": _make_input(str(rec.get("text", "")), str(rec.get("target", ""))),
                    "output": _make_response(str(reasoning), str(predicted)),
                })
        sft_rel = f"SFT/{source}/{benchmark}_sft_data.json"
        _write_json(out_dir / sft_rel, sft_data)
        dataset_info[f"{benchmark}_sft_{source}"] = {
            "file_name": sft_rel,
            "columns": {"prompt": "instruction", "query": "input", "response": "output"},
        }
        counts["sft"][source] = len(sft_data)

        # DPO: within-generation Completed pairs and cross No Need x Completed pairs.
        dpo_data: list[dict[str, Any]] = []
        by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for rec in rows:
            by_pair[(str(rec.get("text", "")).strip(), str(rec.get("target", "")).strip())].append(rec)
        for (text, target), recs in by_pair.items():
            # Keep the original, unstripped text/target in the prompt, as the
            # original builder does (the stripped key is only for grouping).
            user_input = _make_input(
                str(recs[0].get("text", text)), str(recs[0].get("target", target))
            )
            for rec in recs:
                if rec.get("whether_revised") == "Completed" and rec.get("revision_result"):
                    dpo_data.append({
                        "instruction": INSTRUCTION_TEMPLATE,
                        "input": user_input,
                        "chosen": _make_response(str(rec.get("revision_result", "")), str(rec.get("new_answer", ""))),
                        "rejected": _make_response(str(rec.get("reasoning_chain", "")), str(rec.get("predicted_stance", ""))),
                    })
            no_need = [r for r in recs if r.get("whether_revised") == "No Need"]
            completed = [r for r in recs if r.get("whether_revised") == "Completed" and r.get("revision_result")]
            for nn in no_need:
                for cp in completed:
                    dpo_data.append({
                        "instruction": INSTRUCTION_TEMPLATE,
                        "input": user_input,
                        "chosen": _make_response(str(nn.get("reasoning_chain", "")), str(nn.get("predicted_stance", ""))),
                        "rejected": _make_response(str(cp.get("reasoning_chain", "")), str(cp.get("predicted_stance", ""))),
                    })
        dpo_rel = f"DPO/{source}/{benchmark}_dpo_data.json"
        _write_json(out_dir / dpo_rel, dpo_data)
        dataset_info[f"{benchmark}_dpo_{source}"] = {
            "file_name": dpo_rel,
            "ranking": True,
            "columns": {"prompt": "instruction", "query": "input", "chosen": "chosen", "rejected": "rejected"},
        }
        counts["dpo"][source] = len(dpo_data)

    registry = out_dir / "dataset_info.json"
    generated_names = sorted(dataset_info)
    merged_info = _merged_dataset_info(registry, dataset_info)
    with open(registry, "w", encoding="utf-8") as fh:
        json.dump(merged_info, fh, ensure_ascii=False, indent=2)
    dataset_info = merged_info

    excluded_path = out_dir / "excluded_records.jsonl"
    with open(excluded_path, "w", encoding="utf-8") as fh:
        for item in excluded:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {
        "registry": str(registry),
        "dataset_info": dataset_info,
        "generated_datasets": generated_names,
        "counts": counts,
        "excluded_records": str(excluded_path),
    }


def _nonempty_json_list(path: Path) -> bool:
    """Check quickly whether a file starts with a non-empty JSON array."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            while True:
                ch = fh.read(1)
                if not ch:
                    return False
                if ch == "[":
                    break
                if not ch.isspace():
                    return False
            while True:
                ch = fh.read(1)
                if not ch:
                    return False
                if not ch.isspace():
                    return ch != "]"
    except (OSError, UnicodeDecodeError):
        return False


def validate_dataset_info(dataset_dir: str | Path) -> list[dict[str, Any]]:
    dataset_dir = Path(dataset_dir)
    registry = dataset_dir / "dataset_info.json"
    info = json.loads(registry.read_text(encoding="utf-8"))
    results = []
    for name, spec in info.items():
        rel = spec.get("file_name", "")
        path = dataset_dir / rel
        results.append({
            "name": name,
            "file_name": rel,
            "exists": path.exists(),
            "nonempty": _nonempty_json_list(path) if path.exists() else False,
        })
    return results


def build_ablation_from_records(
    records: list[dict[str, Any]],
    out_dir: str | Path,
    benchmark: str = "pstance",
) -> dict[str, Any]:
    """Build the no-audit ablation data from unaudited base-model responses.

    SFT retains only responses whose predicted stance matches the gold stance.
    DPO pairs every correct response with every incorrect response for the same
    post-target input.  The "both removed" variant is the same construction
    restricted to the ``train`` source by the training configuration.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        status = str(rec.get("whether_revised", "")).strip()
        if status in ("No Need", "Completed"):
            # Already-audited records are not raw ablation responses.
            continue
        text = str(rec.get("text", "")).strip()
        target = str(rec.get("target", "")).strip()
        gold = _norm_label(rec.get("stance", rec.get("gold_stance", rec.get("label", ""))))
        pred = _norm_label(rec.get("predicted_stance", rec.get("answer_with_reasoning", "")))
        reasoning = str(rec.get("reasoning_chain", rec.get("reasoning", ""))).strip()
        if not text or not target or not reasoning or pred not in ("Favor", "Against", "Neutral"):
            continue
        source = str(rec.get("source_type", rec.get("source", "train")))
        sample_id = str(rec.get("sample_id") or rec.get("ID") or "").strip()
        item = dict(rec)
        item["_gold"] = gold
        item["_pred"] = pred
        item["_correct"] = pred == gold
        # Group by the post-level sample id (when available) together with the
        # text/target, so distinct posts that happen to share a text are not
        # merged into cross-post preference pairs.
        grouped[source][(sample_id, text, target)].append(item)

    dataset_info: dict[str, dict[str, Any]] = {}
    counts: dict[str, Any] = {"sft": {}, "dpo": {}}
    for source, groups in sorted(grouped.items()):
        sft_data: list[dict[str, Any]] = []
        dpo_data: list[dict[str, Any]] = []
        for _, recs in groups.items():
            user_input = _make_input(
                str(recs[0].get("text", "")), str(recs[0].get("target", ""))
            )
            correct = [r for r in recs if r["_correct"]]
            wrong = [r for r in recs if not r["_correct"]]
            for r in correct:
                sft_data.append({
                    "instruction": INSTRUCTION_TEMPLATE,
                    "input": user_input,
                    "output": _make_response(
                        str(r.get("reasoning_chain", r.get("reasoning", ""))), r["_pred"]
                    ),
                })
            for c in correct:
                for w in wrong:
                    dpo_data.append({
                        "instruction": INSTRUCTION_TEMPLATE,
                        "input": user_input,
                        "chosen": _make_response(
                            str(c.get("reasoning_chain", c.get("reasoning", ""))), c["_pred"]
                        ),
                        "rejected": _make_response(
                            str(w.get("reasoning_chain", w.get("reasoning", ""))), w["_pred"]
                        ),
                    })
        sft_rel = f"SFT/{source}/{benchmark}_ablation_sft_data.json"
        _write_json(out_dir / sft_rel, sft_data)
        dataset_info[f"{benchmark}_sft_ablation_{source}"] = {
            "file_name": sft_rel,
            "columns": {"prompt": "instruction", "query": "input", "response": "output"},
        }
        dpo_rel = f"DPO/{source}/{benchmark}_ablation_dpo_data.json"
        _write_json(out_dir / dpo_rel, dpo_data)
        dataset_info[f"{benchmark}_dpo_ablation_{source}"] = {
            "file_name": dpo_rel,
            "ranking": True,
            "columns": {"prompt": "instruction", "query": "input", "chosen": "chosen", "rejected": "rejected"},
        }
        counts["sft"][source] = len(sft_data)
        counts["dpo"][source] = len(dpo_data)

    registry = out_dir / "dataset_info.json"
    generated_names = sorted(dataset_info)
    merged_info = _merged_dataset_info(registry, dataset_info)
    with open(registry, "w", encoding="utf-8") as fh:
        json.dump(merged_info, fh, ensure_ascii=False, indent=2)
    return {
        "registry": str(registry),
        "dataset_info": merged_info,
        "generated_datasets": generated_names,
        "counts": counts,
    }
