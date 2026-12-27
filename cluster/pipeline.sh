#!/bin/bash
# Full data + training pipeline for a Linux machine or cluster node.
# Usage (from the repository root):
#   bash cluster/pipeline.sh prefetch      # pretrained weights; run where there is internet
#   bash cluster/pipeline.sh smoke         # small data subset + 1-epoch training + evaluation: checks the setup
#   bash cluster/pipeline.sh data          # prefetch, download and build both datasets (~2.5 h, ~10 GB)
#   bash cluster/pipeline.sh train E1      # train one experiment (needs a GPU; works offline after data)
#   bash cluster/pipeline.sh eval runs/E1/weights/best.pt [evaluate.py options]  # needs a GPU; works offline after data
#   bash cluster/pipeline.sh core          # data, then E1-E4 one after another
# Every step can be re-run: finished work is skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
export YOLO_CONFIG_DIR="$PWD/.cache/ultralytics" HF_HOME="$PWD/.cache/huggingface" TORCH_HOME="$PWD/.cache/torch"
PY=${PY:-python3}

prefetch() {
  # Compute nodes are often offline: fetch the pretrained weights training would download on first use.
  # (Ultralytics 8.4 needs nothing else at train time: the AMP check builds its model from YAML, and
  # plots fall back to Pillow's default font when Arial cannot be downloaded.)
  $PY - <<'PYEOF'
from pathlib import Path
from ultralytics.utils.downloads import attempt_download_asset
d = Path(".cache/weights"); d.mkdir(parents=True, exist_ok=True)
for fam in ("yolo26", "yolo11"):
    for size in ("n", "s"):
        print(attempt_download_asset(d / f"{fam}{size}.pt"))
PYEOF
}

data() {
  prefetch
  $PY scripts/oi_build.py select
  $PY scripts/oi_build.py download --workers 32
  $PY scripts/o365_build.py select                          # fetches Objects365 annotations if missing
  $PY scripts/o365_build.py extract --patches 0-50          # ~2.5 min per patch, 50 patches
  $PY scripts/oi_build.py status
  $PY scripts/o365_build.py status
  $PY scripts/build_dataset.py
  $PY scripts/t3_build.py select                            # T3 test sets (Open Images val + test, ~1 min)
  $PY scripts/t3_build.py download --workers 32             # ~6,900 images, ~1.1 GB
  $PY scripts/t3_build.py status
}

smoke() {
  # A few minutes of work on a small subset (plus the first-time annotation downloads, ~7 GB).
  # The selections it makes are the real ones, so `data` afterwards continues from here.
  prefetch
  $PY scripts/oi_build.py select
  $PY scripts/oi_build.py download --limit 30 --workers 16
  $PY scripts/o365_build.py select
  $PY scripts/o365_build.py extract --patches 0
  $PY scripts/build_dataset.py
  $PY scripts/t3_build.py select
  $PY scripts/t3_build.py download --limit 20 --workers 16
  $PY scripts/train.py E1 --smoke "$@"
  $PY scripts/evaluate.py runs/E1_smoke/weights/best.pt "$@"
  echo "smoke test passed (scores of the smoke run mean nothing; do not commit results/eval/E1_smoke)"
}

evaluate() {
  # like train: build_dataset.py is not run here (parallel jobs must not rewrite the image lists)
  if [ ! -f data/yolo/val.txt ]; then
    echo "data/yolo/val.txt missing: run 'bash cluster/pipeline.sh data' first"; exit 1
  fi
  $PY scripts/evaluate.py "$@"
  if [ -f data/t3/selection.csv ]; then $PY scripts/audit.py export "$1"; fi
}

train() {
  # build_dataset.py is NOT run here: several training jobs may start at once and must not
  # rewrite the image lists under each other. Re-run it by hand after the data changes.
  if [ ! -f data/yolo/seen14.yaml ]; then
    echo "data/yolo/seen14.yaml missing: run 'bash cluster/pipeline.sh data' first"; exit 1
  fi
  $PY scripts/train.py "$@"
}

case "${1:-}" in
  prefetch) prefetch ;;
  data) data ;;
  smoke) shift; smoke "$@" ;;
  train) shift; train "$@" ;;
  eval) shift; evaluate "$@" ;;
  core) data; for e in E1 E2 E3 E4; do train "$e"; done ;;
  *) echo "usage: $0 prefetch | smoke [--device 0] | data | train <E1..E8> [train.py options] | eval <weights> [evaluate.py options] | core"; exit 1 ;;
esac
