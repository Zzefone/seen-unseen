#!/bin/bash
# Create the log directory first: mkdir -p logs
# TEMPLATE: extract Objects365 patches in parallel, one array task per patch (faster than the
# sequential `pipeline.sh data`). Run `python scripts/o365_build.py select` once before submitting:
#   sbatch --array=0-50%8 cluster/slurm/o365_extract_array.sbatch     # at most 8 at a time
#SBATCH --job-name=seen-o365
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python3 scripts/o365_build.py extract --patches "$SLURM_ARRAY_TASK_ID"
