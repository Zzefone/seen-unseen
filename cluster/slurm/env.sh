# Sourced by the sbatch templates: load the Python environment on the compute node.
# Edit ONE of the blocks below for your cluster (batch jobs do not read ~/.bashrc).
set +u   # activation scripts (conda in particular) use unset variables

# 1) venv created as in docs/cluster.md
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi

# 2) environment modules
# module load python/3.11 cuda/12.1

# 3) conda (`source activate` does not work in batch jobs without this)
# source "$HOME/miniconda3/etc/profile.d/conda.sh" && conda activate seen

set -u
