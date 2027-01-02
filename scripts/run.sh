#!/usr/bin/env bash
# Shared implementation for the four dataset scripts. All paths start at the repo root.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

case "${1:-}" in
  arena|prism|reddit|energy) dataset=$1; shift ;;
  *) echo "Usage: bash scripts/run.sh {arena|prism|reddit|energy} [SIZE] [--dry-run]" >&2; exit 2 ;;
esac

usage() {
  cat <<EOF
Usage: bash scripts/run_$dataset.sh [0.8B|4B|llama-3B|llama-8B] [--dry-run]
Default: 0.8B. Run from scratch with seeds 17, 29 and 43.
First prepare the inputs with bash scripts/prepare_data.sh $dataset.
PRT_MODELS and PRT_RUNS override the models/ and runs/ parent directories.
--dry-run prints the commands without checking inputs or creating files.
EOF
}

size=0.8B
if [[ $# -gt 0 && $1 != -* ]]; then size=$1; shift; fi
case "$size" in
  0.8B) model=Qwen3.5-0.8B ;;
  4B) model=Qwen3.5-4B ;;
  llama-3B) model=Llama-3.2-3B-Instruct ;;
  llama-8B) model=Llama-3.1-8B-Instruct ;;
  *) usage >&2; exit 2 ;;
esac
dry_run=0
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  --dry-run) dry_run=1; shift ;;
esac
if (( $# )); then usage >&2; exit 2; fi

weights="${PRT_MODELS:-models}/$model"
output="${PRT_RUNS:-runs}/$size/$dataset"
if (( ! dry_run )); then
  if [[ ! -f "$weights/config.json" ]]; then
    echo "Download the pinned $model snapshot to $weights first (see README)." >&2
    exit 1
  fi
  if [[ ! -d "raw/$dataset" || ! -d data/fit/prb || ! -d data/evaluation/prb ]]; then
    echo "Run bash scripts/prepare_data.sh $dataset first." >&2
    exit 1
  fi
  if [[ -e "$output" || -L "$output" ]]; then
    echo "Refusing to overwrite $output. Set PRT_RUNS to a new directory." >&2
    exit 1
  fi
fi

export HF_HUB_OFFLINE=1 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run() {
  printf '%q ' "$@"
  printf '\n'
  if (( ! dry_run )); then "$@"; fi
}

args=(--dataset "$dataset" --data data --size "$size" --model "$weights" --output "$output")
run python -m prt.check --dataset "$dataset" --data data
run python -m prt train "${args[@]}" --plan-queries
run python -m prt predict "${args[@]}"
run python -m prt.score --run "$output" --source "raw/$dataset" --output "$output/score.json"
