#!/bin/bash
# Evaluate one trained model on one GPU (threshold on val, T1, T3, unknown, audit sheets).
# Usage: sbatch cluster/slurm/eval.sbatch runs/E1/weights/best.pt [evaluate.py options]
#
# Submit from the repository root after `mkdir -p logs` (see train.sbatch). Works offline once
# `bash cluster/pipeline.sh data` has run (T3 images included).
##SBATCH --partition=<partition>
##SBATCH --account=<account>
#SBATCH --job-name=ia-seen-eval
# Albator GPUs: nvidia_l4 (24 GB, cheapest in fairshare), nvidia_h100_nvl, nvidia_h200_nvl (14x the L4 weight)
#SBATCH --gres=gpu:nvidia_l4:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# keep the log of earlier attempts when a preempted job is requeued
#SBATCH --open-mode=append
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/slurm/env.sh
nvidia-smi || true
# defaults first, so options given after the weights override them
bash cluster/pipeline.sh eval "$1" --device 0 "${@:2}"
