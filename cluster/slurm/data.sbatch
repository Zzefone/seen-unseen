#!/bin/bash
# Create the log directory first: mkdir -p logs
# TEMPLATE: adjust partition/account/module lines to your cluster. Needs internet access
# (HuggingFace, storage.googleapis.com, open-images-dataset.s3.amazonaws.com). If compute nodes
# are offline, run `bash cluster/pipeline.sh data` on a login / transfer node instead.
#SBATCH --job-name=seen-data
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# module load python/3.11   # or: source activate <env>
bash cluster/pipeline.sh data
