#!/bin/bash
# TEMPLATE: evaluate one trained model on one GPU (threshold on val, T1, T3, unknown, audit sheets).
# Usage: sbatch cluster/slurm/eval.sbatch runs/E1/weights/best.pt [evaluate.py options]
#
# Submit from the repository root after `mkdir -p logs` (see train.sbatch). Works offline once
# `bash cluster/pipeline.sh data` has run (T3 images included).
##SBATCH --partition=<partition>
##SBATCH --account=<account>
#SBATCH --job-name=seen-eval
# some clusters: --gpus=1, or --gres=gpu:<type>:1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/slurm/env.sh
nvidia-smi || true
# defaults first, so options given after the weights override them
bash cluster/pipeline.sh eval "$1" --device 0 "${@:2}"
