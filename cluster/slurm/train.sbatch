#!/bin/bash
# TEMPLATE: one training run on one GPU. Usage: sbatch cluster/slurm/train.sbatch E1 [train.py options]
#
# Submit from the repository root (the job runs in $SLURM_SUBMIT_DIR; SLURM copies this file to a
# spool directory, so paths relative to the script do not work), after `mkdir -p logs`.
# Many clusters also need a partition / account: remove one "#" from the lines below and fill in.
##SBATCH --partition=<partition>
##SBATCH --account=<account>
#SBATCH --job-name=seen-train
# some clusters: --gpus=1, or --gres=gpu:<type>:1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
# if the limit is hit: sbatch cluster/slurm/train.sbatch E1 --resume
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/slurm/env.sh
nvidia-smi || true
# defaults first, so options given after the experiment id override them
bash cluster/pipeline.sh train "$1" --device 0 --workers "${SLURM_CPUS_PER_TASK:-8}" "${@:2}"
