[English](README.md) | [简体中文](README.zh-CN.md)

# CARD: Counterfactual-Augmented Reasoning and Debiasing for Stance Detection

This repository provides data download instructions and preparation scripts,
running and evaluation code, configurations and related documentation for the
paper *Target-Specific Stance Detection with Counterfactual Rewrites and
Audited Rationales*.

CARD rewrites training posts along sentiment and textual-complexity dimensions
while aiming to preserve stance, audits generated rationales for bias and
factual consistency, and trains a stance detector with supervised fine-tuning
(SFT) and direct preference optimization (DPO).

## Requirements

- Python ≥ 3.10. Install the Python dependencies and the NLTK cmudict corpus:

  ```bash
  pip install -r requirements.txt
  python -m nltk.downloader cmudict
  ```

- Training and local test-set inference require a GPU (a single 32 GB GPU is
  sufficient for Qwen3-8B with LoRA). API-backed stages require an
  OpenAI-compatible endpoint.
- Training uses [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) and
  [FlashAttention-2](https://github.com/Dao-AILab/flash-attention); install
  LLaMA-Factory separately and install a `flash-attn` build compatible with
  your torch/CUDA.
- Run commands from the repository root (`python -m card reproduce ...`) or
  install the package in editable mode (`pip install -e .`).

## Quick start

Place the raw data under `data/raw/` (see Data), then run:

```bash
export MODEL_PATH=/path/to/Qwen3-8B

# API settings for the augmentation stages
export CARD_API_BASE_URL="<openai-compatible-base-url>"
export CARD_API_KEY="<api-key>"
export CARD_BASE_MODEL="<base-model-id>"                 # model that generates the candidate responses to be audited (sample-responses)
export CARD_REWRITE_MODEL="<rewrite-model-id>"           # model that generates counterfactual rewrites (rewrite)
export CARD_REVISION_MODEL="<revision-model-id>"         # model that revises rejected rationales (audit)
export CARD_JUDGE_MODEL="<judge-model-id>"               # model used by the bias and fact-consistency judges (audit)
export CARD_SENTIMENT_MODEL="<sentiment-model-id>"       # model for sentiment annotation and the sentiment filter (annotate-sentiment, rewrite)

# Run the four phases
bash scripts/run_pipeline.sh pstance prep
bash scripts/run_pipeline.sh pstance augment
bash scripts/run_pipeline.sh pstance train
bash scripts/run_pipeline.sh pstance validate
# or all four in order:
# bash scripts/run_pipeline.sh pstance all

# Optional: preview commands without running them
DRY_RUN=1 bash scripts/run_pipeline.sh pstance prep
```

SemEval-2016 runs the same way (`prep` builds `results/sem16/prepared.jsonl`
from the official Task A training and trial files):

```bash
bash scripts/run_pipeline.sh sem16 all
```

Phase overview:

- `prep` (data preparation): `verify-data` checks the raw data and spot-checks
  complexity scoring, `build-test` builds the unified test set `test.csv`, and
  `prepare-data` builds the training pool `prepared.jsonl` to be rewritten.
- `augment` (data augmentation), in six sub-stages:
  - `annotate-sentiment`: fills in the sentiment label of each record
  - `rewrite`: generates counterfactual rewrites along the sentiment and complexity dimensions and filters them by rules
  - `compose-audit`: pairs each original post with its retained rewrites as audit inputs
  - `sample-responses`: samples multiple candidate reasoning chains and answers per input from the base model
  - `audit`: runs the bias and fact-consistency judges and revises rejected rationales with the revision model
  - `build-data`: aggregates the audit results into SFT and DPO training data
- `train`: fine-tune on the SFT data with LLaMA-Factory, then train DPO initialized from the SFT LoRA adapter.
- `validate` (evaluation): `predict-local` runs local inference on the test set,
  `eval` computes the evaluation metrics (grouped by sentiment and complexity
  when the corresponding label columns are present), and `tables` writes the
  summary tables and complexity distribution plot.

`annotate-sentiment`, `rewrite`, `sample-responses` and `audit` call the
configured API; `sample-responses` can instead run local GPU inference with
`--local-model` (the runner passes it when `SAMPLE_LOCAL_MODEL` is set).
The most common optional runner variables are `PREPARED_JSONL`, `WORKERS`,
`SAMPLE_LOCAL_MODEL`, `LABEL_TSV` and `DRY_RUN`; the full list, including custom
`DATA_ROOT` and `TEST_CSV` paths, is at the top of `scripts/run_pipeline.sh`.

## Data

The main benchmarks are P-Stance and SemEval-2016. VAST is used for raw-data
verification and complexity analysis, not for SFT/DPO training in this
pipeline.

Download the raw datasets from the official sources and place them under
`data/raw/` (`PStance/`,
`SemEval-2016/stance-data-all-annotations/data-all-annotations/`, `VAST/`):

```bash
python scripts/download_data.py --data-root data --check
# Optional: write local SHA-256 hashes to data/checksums.sha256
# python scripts/download_data.py --data-root data --write-checksums
```

- **P-Stance**: https://github.com/chuchun8/PStance
- **SemEval-2016 Task 6**:
  https://www.saifmohammad.com/WebPages/StanceDataset.htm and
  http://alt.qcri.org/semeval2016/task6/
- **VAST**: https://github.com/emilyallaway/zero-shot-stance

### Generated files

- `build-test` builds the unified test file (`--with-complexity` adds complexity labels).
- `prepare-data --benchmark pstance|sem16` builds the JSONL training pool used by the augmentation stages.

## Configuration

Stage settings live in `configs/pipeline/*.yaml` (global defaults in
`configs/pipeline/default.yaml`), and training settings live in
`configs/llamafactory/*.yaml`. Supported `CARD_*` environment variables take
precedence over YAML values.

The API endpoint, key and model ids can be set as literal fields in each YAML's
`api` block or through the environment variables above; prefer the environment
variables to avoid committing real keys to version control.

## Evaluation

`predict-local` runs local inference on the unified test file and writes
prediction JSONL (optionally attaching group labels with `--label-tsv`). `eval`
reports accuracy, Favg, Rstd and per-class false positive rates;
`--include-neutral` includes Neutral in Rstd for three-class settings, and
`--group-key <field>` adds grouped metrics (e.g. a sentiment or complexity
label; see `--help`). `tables` writes summary tables and a complexity
distribution plot.

Metric definitions:

- **Favg**: macro average of the `Favor` and `Against` F1 scores (SemEval-2016
  `Neutral` is not part of Favg).
- **Rstd**: population standard deviation (ddof=0) of class recalls within each
  subgroup, averaged with equal weight over subgroups.
- **FPR**: for a class `c`, the fraction of posts whose true label is not `c`
  that are predicted as `c`.
- **Unparseable predictions** remain in the denominator and count as incorrect.

A few CPU-only utilities are available for paired bootstrap, joint accuracy
and reference-pool threshold checks (see `python -m card reproduce --help`).

## Reproducibility note

The original experiments used GPT-5-mini, GPT-5 and Gemini-3-flash-preview. If
these models are unavailable at your API provider, configure compatible
substitutes; differences in model versions may change generated data and
metrics.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
