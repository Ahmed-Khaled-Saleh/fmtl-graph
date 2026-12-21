#!/bin/bash -l
#SBATCH --job-name=check-fmtl-graph
#SBATCH --partition=gpumedium
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:gh200:1
#SBATCH --account=project_2009050
#SBATCH --output=check.o%j
#SBATCH --error=check.e%j

# After setup_venv.sh, before any experiment: imports fedai, sees the GPU, finds the datasets in the cache.
#   sbatch infra/roihu/check.sh          (VERBOSE=1 sbatch ...: the tracebacks too)
set -euo pipefail
ROOT=/scratch/project_2009050
CODE=${CODE:-/projappl/project_2009050/fmtl-graph}
VENV=${VENV:-$ROOT/$USER/venvs/fmtl-graph}
# The datasets (Arrow cache) live in <root>/datasets/hf. HF_HOME (token, hub and model cache) is left as you set it.
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$ROOT/datasets/hf}
module --force purge
module load python-pytorch/2.10
srun "$VENV/bin/python" "$CODE/infra/check_env.py"
