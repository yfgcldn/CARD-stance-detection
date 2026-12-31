"""Command-line entry point for the CARD reproduction workflow."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from .config import Settings, apply_default_config, apply_pipeline_config
from .data.loader import read_jsonl, write_jsonl


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)


def cmd_verify(settings: Settings, args: argparse.Namespace) -> int:
    from .verify.checks import verify_data

    report = verify_data(settings.data_root, sample=args.sample)
    out = settings.work_dir / "verify_report.json"
    _write_json(out, report)
    print(json.dumps({"ok": report["ok"], "report": str(out)}, ensure_ascii=False))
    return 0 if report["ok"] else 1


def cmd_rewrite(settings: Settings, args: argparse.Namespace) -> int:
    from .rewrite.service import rewrite_file

    if not args.input or not args.output:
        print("rewrite requires --input and --output", file=sys.stderr)
        return 2
    rows = rewrite_file(
        settings,
        args.input,
        args.output,
        edit_type=args.edit_type,
        direction=args.direction,
        limit=args.limit,
        workers=args.workers,
    )
    failed = [r for r in rows if r.get("error")]
    rule_passed = sum(1 for r in rows if r.get("rule_pass"))
    print(json.dumps({
        "stage": "rewrite",
        "n": len(rows),
        "rule_passed": rule_passed,
        "errors": len(failed),
        "output": str(args.output),
    }, ensure_ascii=False))
    if failed:
        print(
            f"Warning: rewrite failed for {len(failed)} record(s); failed rows are "
            "kept with an 'error' field and skipped by compose-audit. "
            f"First error: {failed[0].get('error', '')}",
            file=sys.stderr,
        )
    if rule_passed == 0:
        print("rewrite: no records passed the rewrite filters", file=sys.stderr)
    return 0 if rule_passed > 0 else 1


def cmd_sample(settings: Settings, args: argparse.Namespace) -> int:
    if not args.input or not args.output:
        print("sample-responses requires --input and --output", file=sys.stderr)
        return 2
    n_samples = args.n_samples if args.n_samples is not None else settings.sample_n
    if n_samples <= 0:
        print("sample-responses requires --n-samples > 0", file=sys.stderr)
        return 2
    try:
        if args.local_model:
            from .inference.local import sample_responses_local

            rows = sample_responses_local(
                settings, args.input, args.output, args.local_model,
                n_samples=n_samples, limit=args.limit,
            )
        else:
            from .inference.service import sample_responses_file

            rows = sample_responses_file(
                settings, args.input, args.output,
                n_samples=n_samples, limit=args.limit, workers=args.workers,
            )
    except Exception as exc:  # noqa: BLE001
        print(str(exc), file=sys.stderr)
        return 1
    failed = sum(1 for r in rows if r.get("error"))
    usable = sum(1 for r in rows if r.get("predicted_stance"))
    if failed:
        print(
            f"Warning: sample-responses failed for {len(rows) - usable} response row(s); "
            "failed rows are kept with an 'error' field and skipped by audit.",
            file=sys.stderr,
        )
    print(json.dumps({
        "stage": "sample-responses",
        "inputs": len({str(r.get("sample_id")) for r in rows}),
        "responses": len(rows),
        "usable_responses": usable,
        "errors": failed,
        "n_samples": n_samples,
        "output": str(args.output),
    }, ensure_ascii=False))
    return 0 if usable > 0 else 1


def cmd_audit(settings: Settings, args: argparse.Namespace) -> int:
    from .audit.service import audit_file

    if not args.input or not args.output:
        print("audit requires --input and --output", file=sys.stderr)
        return 2
    rows = audit_file(settings, args.input, args.output, limit=args.limit, workers=args.workers)
    failed = [r for r in rows if r.get("audit_error")]
    usable = sum(
        1 for r in rows if r.get("whether_revised") in ("No Need", "Completed")
    )
    if failed:
        print(
            f"Warning: audit failed for {len(failed)} record(s); failed records are "
            "recorded with status 'Failed' and discarded by build-data. "
            f"First error: {failed[0].get('audit_error', '')}",
            file=sys.stderr,
        )
    print(json.dumps({
        "stage": "audit",
        "n": len(rows),
        "audit_pass": sum(1 for r in rows if r.get("audit_pass")),
        "no_need": sum(1 for r in rows if r.get("whether_revised") == "No Need"),
        "completed": sum(1 for r in rows if r.get("whether_revised") == "Completed"),
        "errors": len(failed),
        "output": str(args.output),
    }, ensure_ascii=False))
    return 0 if usable > 0 else 1


def cmd_build(settings: Settings, args: argparse.Namespace) -> int:
    from .build.builder import (
        build_ablation_from_records, build_from_records, validate_dataset_info,
    )

    if not args.input or not args.output:
        print("build-data requires --input and --output", file=sys.stderr)
        return 2
    records = read_jsonl(args.input)
    variant = args.variant or "main"
    if variant == "ablation":
        report = build_ablation_from_records(records, args.output, benchmark=args.benchmark or "pstance")
    else:
        report = build_from_records(records, args.output, benchmark=args.benchmark or "pstance")
    checks = validate_dataset_info(args.output)
    generated = set(report.get("generated_datasets", []))
    generated_checks = [c for c in checks if c["name"] in generated]
    counts = report.get("counts", {})
    sft_total = sum(int(v) for v in counts.get("sft", {}).values())
    dpo_total = sum(int(v) for v in counts.get("dpo", {}).values())
    missing_generated = [c["name"] for c in generated_checks if not c["exists"]]
    empty_generated = [
        c["name"] for c in generated_checks
        if c["exists"] and not c["nonempty"]
    ]
    nonempty_generated = [
        c for c in generated_checks if c["exists"] and c["nonempty"]
    ]
    report["registry_checks"] = checks
    report["generated_counts"] = {"sft": sft_total, "dpo": dpo_total}
    report["ok"] = (
        all(c["exists"] for c in checks)
        and bool(generated_checks)
        and bool(nonempty_generated)
        and (sft_total > 0 or dpo_total > 0)
        and not missing_generated
    )
    if empty_generated:
        print(
            "Warning: build-data produced empty dataset(s): "
            + ", ".join(empty_generated),
            file=sys.stderr,
        )
    if not report["ok"]:
        print(
            "build-data produced no usable training entries "
            f"(sft={sft_total}, dpo={dpo_total}, "
            f"missing={missing_generated}, empty={empty_generated}); check --input records",
            file=sys.stderr,
        )
    print(json.dumps({
        "stage": "build-data",
        "registry": report["registry"],
        "counts": report["counts"],
        "generated_counts": report["generated_counts"],
        "empty_generated": empty_generated,
        "excluded_records": report.get("excluded_records"),
        "ok": report["ok"],
    }, ensure_ascii=False))
    return 0 if report["ok"] else 1


def cmd_eval(settings: Settings, args: argparse.Namespace) -> int:
    from .eval.metrics import evaluate_records

    if not args.input:
        print("eval requires --input", file=sys.stderr)
        return 2
    records = read_jsonl(args.input)
    if not records:
        print(f"eval: no prediction records found in {args.input}", file=sys.stderr)
        return 2
    summary = evaluate_records(
        records, group_key=args.group_key, include_neutral=args.include_neutral
    )
    coverage = summary.get("group_coverage")
    if coverage and coverage["labeled"] < coverage["total"]:
        print(
            "Warning: group labels are incomplete: "
            f"{coverage['labeled']}/{coverage['total']} records labeled",
            file=sys.stderr,
        )
    out = Path(args.output) if args.output else settings.work_dir / "eval_summary.json"
    _write_json(out, summary)
    print(json.dumps({"stage": "eval", "output": str(out), **summary}, ensure_ascii=False))
    return 0


def cmd_predict_local(settings: Settings, args: argparse.Namespace) -> int:
    from .eval.local import LocalStanceGenerator, load_eval_rows, predict_local

    if not args.input or not args.output or not args.model_path:
        print(
            "predict-local requires --input, --output and --model-path",
            file=sys.stderr,
        )
        return 2
    rows = load_eval_rows(
        args.input,
        dataset=args.dataset or "pstance",
        label_tsv=args.label_tsv,
        limit=args.limit,
    )
    if not rows:
        print("predict-local: no evaluation rows after filtering", file=sys.stderr)
        return 2
    generator = LocalStanceGenerator(
        args.model_path,
        adapter_path=args.adapter_path,
        attn_implementation=args.attn_implementation,
    )
    predictions = predict_local(
        generator,
        rows,
        args.output,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        temperature=args.temperature,
        use_cot=not args.no_cot,
        progress=True,
    )
    print(json.dumps({
        "stage": "predict-local",
        "n": len(predictions),
        "json_valid": sum(1 for r in predictions if r.get("json_valid")),
        "output": str(args.output),
    }, ensure_ascii=False))
    return 0


def cmd_tables(settings: Settings, args: argparse.Namespace) -> int:
    from .analysis.tables import plot_complexity_scores, write_summary

    if not args.input:
        print("tables requires --input", file=sys.stderr)
        return 2
    records = read_jsonl(args.input)
    if not records:
        print(f"tables: no prediction records found in {args.input}", file=sys.stderr)
        return 2
    out_dir = Path(args.output) if args.output else settings.work_dir / "tables"
    summary = write_summary(
        records, out_dir, group_key=args.group_key,
        include_neutral=args.include_neutral,
    )
    figure = plot_complexity_scores([str(r.get("text", "")) for r in records], out_dir / "complexity_density.png")
    print(json.dumps({
        "stage": "tables",
        "summary": summary["summary_path"],
        "csv": summary["csv_path"],
        "figure": figure,
    }, ensure_ascii=False))
    return 0


def cmd_annotate(settings: Settings, args: argparse.Namespace) -> int:
    from .rewrite.service import annotate_sentiment_file

    if not args.input or not args.output:
        print("annotate-sentiment requires --input and --output", file=sys.stderr)
        return 2
    rows = annotate_sentiment_file(
        settings, args.input, args.output, limit=args.limit, workers=args.workers
    )
    failed = [r for r in rows if r.get("sentiment_error")]
    if failed:
        print(
            f"Warning: annotate-sentiment failed for {len(failed)} record(s); records "
            "without sentiment_pred cannot be emotion-rewritten. "
            f"First error: {failed[0].get('sentiment_error', '')}",
            file=sys.stderr,
        )
    print(json.dumps({
        "stage": "annotate-sentiment",
        "n": len(rows),
        "errors": len(failed),
        "output": str(args.output),
    }, ensure_ascii=False))
    return 0 if len(failed) < len(rows) else 1


def cmd_train(settings: Settings, args: argparse.Namespace) -> int:
    if not args.config:
        print("train requires --config <llamafactory yaml>", file=sys.stderr)
        return 2
    if not Path(args.config).exists():
        print(f"Config file not found: {args.config}", file=sys.stderr)
        return 2
    cli = os.environ.get("LLAMAFACTORY_CLI", "llamafactory-cli")
    cmd = [cli, "train", args.config]
    for key, value in [
        ("dataset_dir", args.dataset_dir),
        ("output_dir", args.output_dir),
        ("model_name_or_path", args.model_path),
        ("adapter_name_or_path", args.adapter_path),
    ]:
        if value:
            cmd.append(f"{key}={value}")
    for override in args.set or []:
        if "=" not in override:
            print(f"Invalid --set value (expected key=value): {override}", file=sys.stderr)
            return 2
        cmd.append(override)
    if args.dry_run:
        print(json.dumps({"stage": "train", "command": cmd, "dry_run": True}, ensure_ascii=False))
        return 0
    try:
        completed = subprocess.run(cmd, check=False)
        return completed.returncode
    except FileNotFoundError:
        print(f"LLaMA-Factory CLI not found: {cli}", file=sys.stderr)
        return 1


def cmd_build_test(settings: Settings, args: argparse.Namespace) -> int:
    from .data.unified import save_unified_test

    if not args.output:
        print("build-test requires --output", file=sys.stderr)
        return 2
    try:
        n = save_unified_test(
            args.data_root,
            args.output,
            with_complexity=args.with_complexity,
            complexity_threshold=settings.complexity_threshold,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"build-test: {exc}", file=sys.stderr)
        return 2
    if n == 0:
        print("build-test: produced no records", file=sys.stderr)
        return 2
    print(json.dumps({
        "stage": "build-test",
        "n": n,
        "with_complexity": bool(args.with_complexity),
        "output": str(args.output),
    }, ensure_ascii=False))
    return 0


def cmd_prepare(settings: Settings, args: argparse.Namespace) -> int:
    from .data.sampling import prepare_lightweight_sample

    if not args.output:
        print("prepare-data requires --output", file=sys.stderr)
        return 2
    if args.n_records is not None and args.n_records <= 0:
        print("prepare-data requires --n-records > 0", file=sys.stderr)
        return 2
    benchmark = args.benchmark or "pstance"
    try:
        rows = prepare_lightweight_sample(
            settings.data_root,
            n_records=args.n_records,
            seed=args.seed,
            benchmark=benchmark,
            complexity_threshold=settings.complexity_threshold,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"prepare-data: {exc}", file=sys.stderr)
        return 2
    if not rows:
        print("prepare-data: produced no records", file=sys.stderr)
        return 2
    write_jsonl(args.output, rows)
    print(json.dumps({
        "stage": "prepare-data", "n": len(rows), "benchmark": benchmark,
        "output": str(args.output),
    }, ensure_ascii=False))
    return 0


def cmd_compose(settings: Settings, args: argparse.Namespace) -> int:
    from .data.sampling import compose_audit_inputs

    if not args.input or not args.rewrites or not args.output:
        print("compose-audit requires --input, --rewrites and --output", file=sys.stderr)
        return 2
    try:
        rows = compose_audit_inputs(args.input, args.rewrites, args.output)
    except ValueError as exc:
        print(f"compose-audit: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "stage": "compose-audit", "n": len(rows), "output": str(args.output),
    }, ensure_ascii=False))
    return 0


def cmd_paired_bootstrap(settings: Settings, args: argparse.Namespace) -> int:
    from .eval.metrics import paired_bootstrap_favg_diff

    if not args.input or not args.compare:
        print("paired-bootstrap requires --input and --compare", file=sys.stderr)
        return 2
    records_a = read_jsonl(args.input)
    records_b = read_jsonl(args.compare)
    if not records_a or not records_b:
        print("paired-bootstrap: no prediction records found", file=sys.stderr)
        return 2
    try:
        result = paired_bootstrap_favg_diff(
            records_a, records_b,
            n_boot=settings.bootstrap_replicates,
            seed=settings.random_seed,
        )
    except ValueError as exc:
        print(f"paired-bootstrap: {exc}", file=sys.stderr)
        return 2
    out = Path(args.output) if args.output else settings.work_dir / "paired_bootstrap.json"
    _write_json(out, result)
    print(json.dumps({"stage": "paired-bootstrap", "output": str(out), **result}, ensure_ascii=False))
    return 0


def cmd_joint_accuracy(settings: Settings, args: argparse.Namespace) -> int:
    from .eval.paired import joint_accuracy

    if not args.input or not args.compare or not args.pairs:
        print("joint-accuracy requires --input (original predictions), --compare (rewrite predictions) and --pairs", file=sys.stderr)
        return 2
    originals = read_jsonl(args.input)
    rewrites = read_jsonl(args.compare)
    pairs = read_jsonl(args.pairs)
    try:
        result = joint_accuracy(originals, rewrites, pairs)
    except ValueError as exc:
        print(f"joint-accuracy: {exc}", file=sys.stderr)
        return 2
    out = Path(args.output) if args.output else settings.work_dir / "joint_accuracy.json"
    _write_json(out, result)
    print(json.dumps({"stage": "joint-accuracy", "output": str(out), **result}, ensure_ascii=False))
    return 0


def cmd_compute_threshold(settings: Settings, args: argparse.Namespace) -> int:
    from .data.reference_pool import compute_reference_threshold

    try:
        result = compute_reference_threshold(
            settings.data_root, threshold=settings.complexity_threshold
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"compute-threshold: {exc}", file=sys.stderr)
        return 2
    out = Path(args.output) if args.output else settings.work_dir / "reference_threshold.json"
    _write_json(out, result)
    print(json.dumps({
        "stage": "compute-threshold",
        "output": str(out),
        "counts": result["counts"],
        "total": result["total"],
        "median": result["median"],
        "configured_threshold": result["configured_threshold"],
    }, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="card", description="CARD reproduction CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    rep = sub.add_parser("reproduce", help="run a pipeline stage")
    rep.add_argument(
        "--stage",
        required=True,
        choices=[
            "prepare-data", "verify-data", "build-test", "compute-threshold",
            "annotate-sentiment", "rewrite", "sample-responses", "compose-audit",
            "audit", "build-data", "train", "predict-local", "eval", "tables",
            "paired-bootstrap", "joint-accuracy",
        ],
    )
    rep.add_argument("--data-root", default="data")
    rep.add_argument("--work-dir", default="results")
    rep.add_argument("--input")
    rep.add_argument("--output")
    rep.add_argument("--limit", type=int)
    rep.add_argument("--sample", type=int, default=3)
    rep.add_argument("--edit-type")
    rep.add_argument("--direction")
    rep.add_argument("--benchmark", help="benchmark for prepare-data/build-data (pstance / sem16)")
    rep.add_argument("--config")
    rep.add_argument("--workers", type=int, default=2)
    rep.add_argument("--n-samples", type=int, default=None, help="responses per input (default from sampling.yaml: 3)")
    rep.add_argument("--local-model", help="local model path for GPU sample-responses")
    rep.add_argument("--variant", choices=["main", "ablation"], default="main", help="build-data variant")
    rep.add_argument("--dataset-dir", help="override dataset_dir for train")
    rep.add_argument("--output-dir", help="override output_dir for train")
    rep.add_argument("--model-path", help="override model_name_or_path for train")
    rep.add_argument("--dry-run", action="store_true", help="print train command without running (train stage only)")
    rep.add_argument("--compare", help="second prediction JSONL (paired-bootstrap) or rewrite predictions (joint-accuracy)")
    rep.add_argument("--pairs", help="paired original-rewrite JSONL for joint-accuracy")
    rep.add_argument("--group-key", help="optional field name for grouped evaluation")
    rep.add_argument("--n-records", type=int, default=None, help="records to sample for prepare-data (default: full pool: 19,417 P-Stance train+dev / 2,914 SemEval train+trial)")
    rep.add_argument("--seed", type=int, default=20261230, help="sampling seed for prepare-data")
    rep.add_argument("--rewrites", help="rewrite JSONL for compose-audit")
    rep.add_argument("--adapter-path", help="LoRA adapter for predict-local or train override")
    rep.add_argument("--dataset", help="dataset filter for predict-local (pstance/sem16/vast)")
    rep.add_argument("--label-tsv", help="optional labeled TSV providing sentiment/density groups")
    rep.add_argument("--batch-size", type=int, default=32, help="batch size for predict-local")
    rep.add_argument("--max-new-tokens", type=int, default=2048, help="generation budget for predict-local")
    rep.add_argument("--temperature", type=float, default=None, help="sampling temperature (default greedy)")
    rep.add_argument("--no-cot", action="store_true", help="use no-reasoning evaluation prompt")
    rep.add_argument("--attn-implementation", help="optional transformers attn_implementation (e.g. flash_attention_2)")
    rep.add_argument("--include-neutral", action="store_true", help="include Neutral in Rstd labels (SemEval/VAST)")
    rep.add_argument("--with-complexity", action="store_true", help="add density_score/density_label in build-test")
    rep.add_argument("--set", action="append", help="extra LLaMA-Factory override key=value")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.dry_run and args.stage != "train":
        print("--dry-run is only supported for the train stage", file=sys.stderr)
        return 2
    settings = Settings.from_env(data_root=args.data_root, work_dir=args.work_dir)
    root = Path(__file__).resolve().parents[1]
    settings = apply_default_config(settings, root / "configs" / "pipeline" / "default.yaml")
    default_cfg = {
        "rewrite": "configs/pipeline/rewrite.yaml",
        "audit": "configs/pipeline/multi_agent.yaml",
        "sample-responses": "configs/pipeline/sampling.yaml",
        "annotate-sentiment": "configs/pipeline/rewrite.yaml",
    }.get(args.stage)
    cfg_path = Path(args.config) if args.config else (root / default_cfg if default_cfg else None)
    if cfg_path is not None:
        if not cfg_path.exists():
            print(f"Config file not found: {cfg_path}", file=sys.stderr)
            return 2
        settings = apply_pipeline_config(settings, cfg_path)
    if args.stage == "prepare-data":
        return cmd_prepare(settings, args)
    if args.stage == "verify-data":
        return cmd_verify(settings, args)
    if args.stage == "build-test":
        return cmd_build_test(settings, args)
    if args.stage == "compute-threshold":
        return cmd_compute_threshold(settings, args)
    if args.stage == "paired-bootstrap":
        return cmd_paired_bootstrap(settings, args)
    if args.stage == "joint-accuracy":
        return cmd_joint_accuracy(settings, args)
    if args.stage == "rewrite":
        return cmd_rewrite(settings, args)
    if args.stage == "sample-responses":
        return cmd_sample(settings, args)
    if args.stage == "compose-audit":
        return cmd_compose(settings, args)
    if args.stage == "audit":
        return cmd_audit(settings, args)
    if args.stage == "build-data":
        return cmd_build(settings, args)
    if args.stage == "eval":
        return cmd_eval(settings, args)
    if args.stage == "tables":
        return cmd_tables(settings, args)
    if args.stage == "annotate-sentiment":
        return cmd_annotate(settings, args)
    if args.stage == "train":
        return cmd_train(settings, args)
    if args.stage == "predict-local":
        return cmd_predict_local(settings, args)
    return 0
