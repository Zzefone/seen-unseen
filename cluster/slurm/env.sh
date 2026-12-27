# Sourced by the sbatch templates: load the Python environment on the compute node.
# Batch jobs do not read ~/.bashrc. Albator has no conda or modules: the environment is a uv venv
# in home (docs/cluster.md, section 1). Set SEEN_VENV to use another location.
set +u   # activation scripts may use unset variables
VENV="${SEEN_VENV:-$HOME/venvs/seen}"
if [ -f "$VENV/bin/activate" ]; then
  source "$VENV/bin/activate"
elif [ -f .venv/bin/activate ]; then
  source .venv/bin/activate
else
  echo "no Python environment found at $VENV or .venv (see docs/cluster.md section 1)"; exit 1
fi
set -u
