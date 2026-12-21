#!/bin/bash -l
#SBATCH --job-name=check-fmtl-graph
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH --time=00:30:00
#SBATCH --account=project_462001387
#SBATCH --output=check.o%j
#SBATCH --error=check.e%j

# After build.sh and setup_dev.sh, before any experiment: imports fedai, sees the GPU, finds the datasets.
#   sbatch infra/lumi/check.sh          (VERBOSE=1 sbatch ...: the tracebacks too)
set -euo pipefail
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-/scratch/project_462001387/datasets/hf}   # as setup_dev.sh
PROJ=${PROJ:-/scratch/project_462001387}
APPL=${APPL:-/projappl/project_462001387}
CODE=${CODE:-$APPL/fmtl-graph}
SIF=${SIF:-$PROJ/$USER/containers/fmtl-graph-latest.sif}
VENV=${VENV:-$PROJ/$USER/venvs/fmtl-graph}
module purge
module load Local-LAIF lumi-aif-singularity-bindings
export MIOPEN_USER_DB_PATH=/tmp/$USER-miopen-$SLURM_JOB_ID MIOPEN_CUSTOM_CACHE_DIR=/tmp/$USER-miopen-$SLURM_JOB_ID
echo "image: $(readlink -f "$SIF")"
srun singularity exec -B "$PROJ,$APPL" --env HF_DATASETS_CACHE="$HF_DATASETS_CACHE" "$SIF" "$VENV/bin/python" "$CODE/infra/check_env.py"
