#!/bin/bash
# Full data + training pipeline for a Linux machine or cluster node with internet access.
# Usage (from the repository root):
#   bash cluster/pipeline.sh data          # download and build both datasets (~2.5 h, ~10 GB disk)
#   bash cluster/pipeline.sh train E1      # train one experiment (needs a GPU)
#   bash cluster/pipeline.sh core          # data, then E1-E4 one after another
# Every step can be re-run: finished work is skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
export YOLO_CONFIG_DIR="$PWD/.cache/ultralytics" HF_HOME="$PWD/.cache/huggingface" TORCH_HOME="$PWD/.cache/torch"
PY=${PY:-python3}

data() {
  $PY scripts/oi_build.py select
  $PY scripts/oi_build.py download --workers 32
  $PY scripts/o365_build.py select                          # fetches Objects365 annotations if missing
  $PY scripts/o365_build.py extract --patches 0-50          # ~2.5 min per patch, 50 patches
  $PY scripts/oi_build.py status
  $PY scripts/o365_build.py status
  $PY scripts/build_dataset.py
}

train() {
  $PY scripts/build_dataset.py
  $PY scripts/train.py "$1" "${@:2}"
}

case "${1:-}" in
  data) data ;;
  train) shift; train "$@" ;;
  core) data; for e in E1 E2 E3 E4; do train "$e"; done ;;
  *) echo "usage: $0 data | train <E1..E8> [train.py options] | core"; exit 1 ;;
esac
