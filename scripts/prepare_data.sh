#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ $# != 1 ]]; then
  echo "Usage: bash scripts/prepare_data.sh {arena|prism|reddit|energy|all}" >&2
  exit 2
fi
case "$1" in
  all) datasets=(arena prism reddit energy) ;;
  arena|prism|reddit|energy) datasets=("$1") ;;
  -h|--help)
    echo "Usage: bash scripts/prepare_data.sh {arena|prism|reddit|energy|all}"
    echo "Downloads pinned text datasets. For energy, set ENERGY_ZIP or use ../EnergyBridge-Pref.zip."
    exit 0 ;;
  *) echo "Unknown dataset: $1" >&2; exit 2 ;;
esac

export PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for ds in "${datasets[@]}"; do
  python scripts/fetch_data.py "$ds"
  if [[ ! -e "data/fit/prb/${ds}_fit_histories.jsonl" ]]; then
    HF_HUB_OFFLINE=1 python -m prt.prepare "$ds" "raw/$ds" data
  fi
  HF_HUB_OFFLINE=1 python -m prt.check --dataset "$ds" --data data
done
