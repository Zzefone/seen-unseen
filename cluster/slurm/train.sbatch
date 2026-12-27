#!/bin/bash
# One training run on one GPU. Usage: sbatch -J ia-seen-E1 cluster/slurm/train.sbatch E1 [train.py options]
# After preemption the requeued job runs the same command and scripts/train.py resumes automatically.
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
#SBATCH --job-name=ia-seen-train
# Albator GPUs: nvidia_l4 (24 GB, cheapest in fairshare), nvidia_h100_nvl, nvidia_h200_nvl (14x the L4 weight)
#SBATCH --gres=gpu:nvidia_l4:1
#SBATCH --cpus-per-task=8
# check the real use after E1 with: sacct -j <jobid> --format=MaxRSS (then lower it)
#SBATCH --mem=24G
# if the time limit is hit, submit the same command again: it resumes from the last checkpoint
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# keep the log of earlier attempts when a preempted job is requeued
#SBATCH --open-mode=append
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/slurm/env.sh
nvidia-smi || true
# defaults first, so options given after the experiment id override them
bash cluster/pipeline.sh train "$1" --device 0 --workers "${SLURM_CPUS_PER_TASK:-8}" "${@:2}"
