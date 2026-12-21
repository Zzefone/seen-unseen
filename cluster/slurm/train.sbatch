#!/bin/bash
# Create the log directory first: mkdir -p logs
# TEMPLATE: one training run on one GPU. Usage: sbatch cluster/slurm/train.sbatch E1 [train.py options]
#SBATCH --job-name=seen-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# module load cuda python   # or: source activate <env>
nvidia-smi || true
bash cluster/pipeline.sh train "$@" --device 0 --workers "${SLURM_CPUS_PER_TASK:-8}"
