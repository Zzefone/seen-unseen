#!/bin/bash
# TEMPLATE: extract Objects365 patches in parallel, one array task per patch (faster than the
# sequential `pipeline.sh data`). Run `python scripts/o365_build.py select` once before submitting:
#   sbatch --array=0-50%4 cluster/slurm/o365_extract_array.sbatch     # at most 4 at a time (be gentle with HuggingFace)
#
# Submit from the repository root (the job runs in $SLURM_SUBMIT_DIR; SLURM copies this file to a
# spool directory, so paths relative to the script do not work), after `mkdir -p logs`.
# Many clusters also need a partition / account: remove one "#" from the lines below and fill in.
##SBATCH --partition=<partition>
##SBATCH --account=<account>
#SBATCH --job-name=seen-o365
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/slurm/env.sh
python3 scripts/o365_build.py extract --patches "$SLURM_ARRAY_TASK_ID"
