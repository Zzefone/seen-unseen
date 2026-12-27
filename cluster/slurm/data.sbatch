#!/bin/bash
# TEMPLATE: adjust the #SBATCH lines and cluster/slurm/env.sh to your cluster. Needs internet access
# (HuggingFace, storage.googleapis.com, open-images-dataset.s3.amazonaws.com). If compute nodes
# are offline, run `bash cluster/pipeline.sh data` on a login / transfer node instead.
#
# Submit from the repository root (the job runs in $SLURM_SUBMIT_DIR; SLURM copies this file to a
# spool directory, so paths relative to the script do not work), after `mkdir -p logs`.
# Many clusters also need a partition / account: remove one "#" from the lines below and fill in.
##SBATCH --partition=<partition>
##SBATCH --account=<account>
#SBATCH --job-name=seen-data
#SBATCH --cpus-per-task=8
# measured peak: 5.9 GB (Objects365 select)
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/slurm/env.sh
bash cluster/pipeline.sh data
