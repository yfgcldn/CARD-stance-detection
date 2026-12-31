#!/usr/bin/env bash
# Run the complete CARD reproduction pipeline for one benchmark on one server,
# either as four phases (prep, augment, train, validate) or all at once.
#
# Required environment variables:
#   MODEL_PATH=/path/to/Qwen3-8B   (needed for the train / validate / all phases)
#   API settings (endpoint/key/models) can come from environment variables or
#   directly from the api: block in configs/pipeline/*.yaml.
#
# Usage:
#   bash scripts/run_pipeline.sh pstance [prep|augment|train|validate|all]
#   PREPARED_JSONL=results/sem16/prepared.jsonl bash scripts/run_pipeline.sh sem16 augment
#
# Phases:
#   prep     : verify-data, build-test, prepare-data (P-Stance train+dev or
#              SemEval-2016 Task A train+trial)
#   augment  : annotate-sentiment, rewrite, compose-audit, sample-responses,
#              audit, build-data
#   train    : LLaMA-Factory SFT then DPO
#   validate : predict-local, eval (sentiment/density groups), tables
#   all      : all four phases in order (default)
#
# Optional environment variables (full list):
#   PREPARED_JSONL (default: $OUT_DIR/prepared.jsonl; prep builds it with prepare-data)
#   DATA_ROOT (default: data; raw data is read from $DATA_ROOT/raw)
#   TEST_CSV (default: $DATA_ROOT/eval/test.csv; an existing file is reused by prep)
#   If the data directory is elsewhere, set DATA_ROOT and set TEST_CSV explicitly
#   when the test file is outside $DATA_ROOT/eval/.
#   OUT_DIR (default: results/<benchmark>)
#   TRAIN_DIR (default: results/training_data_<benchmark>)
#   SAVE_DIR (default: saves)
#   LABEL_TSV (optional, passed to predict-local as --label-tsv)
#   WORKERS (default: 4), BATCH_SIZE (default: 64), MAX_NEW_TOKENS (default: 2048)
#   ATTN_IMPL (default: flash_attention_2; set empty to omit)
#   SAMPLE_LOCAL_MODEL (optional local model path; enables GPU sample-responses)
#   PYTHON (default: python), LLAMAFACTORY_CLI (default: llamafactory-cli)
#   DRY_RUN=1 to print commands without executing them
#   CARD_* tuning environment variables take precedence over pipeline YAML
#   values (e.g. CARD_SAMPLE_N, CARD_SAMPLE_TEMPERATURE, CARD_REWRITE_TEMPERATURE).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BENCH="${1:-pstance}"
PHASE="${2:-all}"
case "$BENCH" in
  pstance|sem16) ;;
  *) echo "Usage: bash scripts/run_pipeline.sh <pstance|sem16> [prep|augment|train|validate|all]" >&2; exit 2 ;;
esac
case "$PHASE" in
  prep|augment|train|validate|all) ;;
  *) echo "Unknown phase '$PHASE'; use prep|augment|train|validate|all" >&2; exit 2 ;;
esac

PYTHON="${PYTHON:-python}"
if [ "$PHASE" = "train" ] || [ "$PHASE" = "validate" ] || [ "$PHASE" = "all" ]; then
  if [ -z "${MODEL_PATH:-}" ]; then
    echo "Error: set MODEL_PATH to the local Qwen3-8B directory (needed for train/validate)" >&2
    exit 2
  fi
fi

DATA_ROOT="${DATA_ROOT:-data}"
OUT_DIR="${OUT_DIR:-results/$BENCH}"
TRAIN_DIR="${TRAIN_DIR:-results/training_data_$BENCH}"
SAVE_DIR="${SAVE_DIR:-saves}"
TEST_CSV="${TEST_CSV:-$DATA_ROOT/eval/test.csv}"
LABEL_TSV="${LABEL_TSV:-}"
WORKERS="${WORKERS:-4}"
BATCH_SIZE="${BATCH_SIZE:-64}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
ATTN_IMPL="${ATTN_IMPL-flash_attention_2}"
DRY_RUN="${DRY_RUN:-0}"

if [ -n "${PREPARED_JSONL:-}" ]; then
  PREPARED="$PREPARED_JSONL"
else
  PREPARED="$OUT_DIR/prepared.jsonl"
fi

run() {
  echo "+ $*"
  if [ "$DRY_RUN" != "1" ]; then
    "$@"
  fi
}

card() {
  run "$PYTHON" -m card reproduce "$@"
}

ensure_dirs() {
  if [ "$DRY_RUN" != "1" ]; then
    mkdir -p "$OUT_DIR" "$TRAIN_DIR" "$SAVE_DIR" logs "$(dirname "$TEST_CSV")"
  fi
}

phase_prep() {
  # 1. Verify raw data and build the unified test file if absent.
  card --stage verify-data --data-root "$DATA_ROOT"
  if [ -s "$TEST_CSV" ]; then
    echo "Using existing test file: $TEST_CSV"
  else
    card --stage build-test --data-root "$DATA_ROOT" \
      --output "$TEST_CSV" --with-complexity
  fi
  # 2. Prepare the benchmark training pool (P-Stance train+dev 19,417 records,
  #    or SemEval-2016 Task A training+trial 2,914 records).
  if [ -z "${PREPARED_JSONL:-}" ]; then
    card --stage prepare-data --data-root "$DATA_ROOT" --benchmark "$BENCH" \
      --output "$PREPARED"
  fi
}

phase_augment() {
  if [ "$DRY_RUN" != "1" ] && [ ! -s "$PREPARED" ]; then
    echo "Error: prepared corpus not found or empty: $PREPARED (run prep or set PREPARED_JSONL)" >&2
    exit 2
  fi
  # Sentiment annotation and counterfactual rewriting.
  card --stage annotate-sentiment \
    --input "$PREPARED" --output "$OUT_DIR/sentiment.jsonl" --workers "$WORKERS"
  card --stage rewrite \
    --input "$OUT_DIR/sentiment.jsonl" --output "$OUT_DIR/rewrites.jsonl" --workers "$WORKERS"
  # Compose audit inputs, sample reasoning chains, run multi-agent audit.
  card --stage compose-audit \
    --input "$OUT_DIR/sentiment.jsonl" --rewrites "$OUT_DIR/rewrites.jsonl" \
    --output "$OUT_DIR/audit_inputs.jsonl"
  SAMPLE_ARGS=(--stage sample-responses
    --input "$OUT_DIR/audit_inputs.jsonl" --output "$OUT_DIR/responses.jsonl" --workers "$WORKERS")
  if [ -n "${SAMPLE_LOCAL_MODEL:-}" ]; then
    SAMPLE_ARGS+=(--local-model "$SAMPLE_LOCAL_MODEL")
  fi
  card "${SAMPLE_ARGS[@]}"
  card --stage audit \
    --input "$OUT_DIR/responses.jsonl" --output "$OUT_DIR/audited.jsonl" --workers "$WORKERS"
  # Build SFT/DPO training JSON for this benchmark.
  card --stage build-data \
    --input "$OUT_DIR/audited.jsonl" --output "$TRAIN_DIR" --benchmark "$BENCH"
}

phase_train() {
  # Train full SFT and DPO adapters with LLaMA-Factory defaults.
  card --stage train \
    --config "configs/llamafactory/${BENCH}_sft.yaml" \
    --model-path "$MODEL_PATH" --dataset-dir "$TRAIN_DIR" \
    --output-dir "$SAVE_DIR/${BENCH}_sft"
  card --stage train \
    --config "configs/llamafactory/${BENCH}_dpo.yaml" \
    --model-path "$MODEL_PATH" --adapter-path "$SAVE_DIR/${BENCH}_sft" \
    --dataset-dir "$TRAIN_DIR" --output-dir "$SAVE_DIR/${BENCH}_dpo"
}

phase_validate() {
  # Full test-set inference and evaluation.
  PRED_ARGS=(--stage predict-local --input "$TEST_CSV" --dataset "$BENCH" \
    --model-path "$MODEL_PATH" --adapter-path "$SAVE_DIR/${BENCH}_dpo" \
    --output "$OUT_DIR/predictions_dpo.jsonl" \
    --batch-size "$BATCH_SIZE" --max-new-tokens "$MAX_NEW_TOKENS")
  if [ -n "$ATTN_IMPL" ]; then
    PRED_ARGS+=(--attn-implementation "$ATTN_IMPL")
  fi
  if [ -n "$LABEL_TSV" ]; then
    PRED_ARGS+=(--label-tsv "$LABEL_TSV")
  fi
  card "${PRED_ARGS[@]}"

  EVAL_ARGS=(--stage eval --input "$OUT_DIR/predictions_dpo.jsonl")
  if [ "$BENCH" = "sem16" ]; then
    EVAL_ARGS+=(--include-neutral)
  fi
  card "${EVAL_ARGS[@]}" --output "$OUT_DIR/eval_dpo_sent.json" --group-key sentiment_result
  card "${EVAL_ARGS[@]}" --output "$OUT_DIR/eval_dpo_comp.json" --group-key density_label
  TABLE_ARGS=(--stage tables --input "$OUT_DIR/predictions_dpo.jsonl" --output "$OUT_DIR/tables")
  if [ "$BENCH" = "sem16" ]; then
    TABLE_ARGS+=(--include-neutral)
  fi
  card "${TABLE_ARGS[@]}"
}

ensure_dirs
case "$PHASE" in
  prep) phase_prep ;;
  augment) phase_augment ;;
  train) phase_train ;;
  validate) phase_validate ;;
  all)
    phase_prep
    phase_augment
    phase_train
    phase_validate
    ;;
esac
