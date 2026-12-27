#!/bin/bash
# Setup check before the real runs: small data subset, 1-epoch training and evaluation on one GPU.
# Usage: sbatch cluster/slurm/smoke.sbatch   (needs internet: HuggingFace, storage.googleapis.com, S3)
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
#SBATCH --job-name=ia-seen-smoke
#SBATCH --cpus-per-task=8
# Albator GPUs: nvidia_l4 (24 GB, cheapest in fairshare), nvidia_h100_nvl, nvidia_h200_nvl
#SBATCH --gres=gpu:nvidia_l4:1
# measured peak: 5.9 GB (Objects365 select); never run this on the login node (4 GiB limit)
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# keep the log of earlier attempts when a preempted job is requeued
#SBATCH --open-mode=append
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/slurm/env.sh
nvidia-smi || true
bash cluster/pipeline.sh smoke --device 0
