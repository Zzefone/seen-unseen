#!/bin/bash
# Extract Objects365 patches in parallel, one array task per patch (faster than the
# sequential `pipeline.sh data`). Run `python scripts/o365_build.py select` once before submitting:
#   sbatch --array=0-50%4 cluster/slurm/o365_extract_array.sbatch     # at most 4 at a time (be gentle with HuggingFace)
#
# Submit from the repository root (the job runs in $SLURM_SUBMIT_DIR; SLURM copies this file to a
# spool directory, so paths relative to the script do not work), after `mkdir -p logs`.
# Albator (Telecom SudParis): account / partition / QoS below; check with `sbatch --test-only <file>`.
# Account ima_7216 = "artificial intelligence for vr/ar"; use pro_7235 if this project belongs to that course.
# Add a course comment if the teacher's permission asks for one:
##SBATCH --comment="<course>"
#SBATCH --account=ima_7216
#SBATCH --partition=preemptable
#SBATCH --qos=preemptable
# preempted jobs are killed at once and requeued (up to 5 times); every step here can restart
#SBATCH --requeue
#SBATCH --job-name=ia-seen-o365
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%A_%a.out
# keep the log of earlier attempts when a preempted job is requeued
#SBATCH --open-mode=append
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/slurm/env.sh
python3 scripts/o365_build.py extract --patches "$SLURM_ARRAY_TASK_ID"
