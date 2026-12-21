#!/bin/bash -l
#SBATCH --job-name=build-fmtl-graph
#SBATCH --partition=small-g     # the project has GPU hours only: build on a GPU node
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=128G              # /tmp is in RAM on compute nodes: the unpacked image lives there
#SBATCH --time=03:00:00
#SBATCH --account=project_462001387
#SBATCH --output=build.o%j
#SBATCH --error=build.e%j

# Builds the container from fmtl_graph.def (unprivileged PRoot build) and links fmtl-graph-latest.sif to it.
# Only needed when fedai's dependencies change. Clone fedai first (setup_dev.sh does it, or git clone it), then:
#   sbatch infra/lumi/build.sh
set -euo pipefail
PROJ=${PROJ:-/scratch/project_462001387}
APPL=${APPL:-/projappl/project_462001387}
CODE=${CODE:-$APPL/fmtl-graph}
FEDAI=${FEDAI:-$APPL/fedai}
# Pin the exact release (ls /appl/local/laifs/containers/) instead of -latest, for reproducibility
BASE_SIF=${BASE_SIF:-$(readlink -f /appl/local/laifs/containers/lumi-multitorch-latest.sif)}
OUT=${OUT:-$PROJ/$USER/containers/fmtl-graph-$(basename "$BASE_SIF" .sif | sed 's/^lumi-multitorch-//').sif}
mkdir -p "$(dirname "$OUT")"
[ -f "$FEDAI/pyproject.toml" ] || { echo "missing $FEDAI/pyproject.toml: git clone https://github.com/Ahmed-Khaled-Saleh/fedai.git $FEDAI" >&2; exit 1; }

module purge
module load CrayEnv
module load PRoot
echo "base: $BASE_SIF"
echo "out:  $OUT"
export SINGULARITY_TMPDIR=/tmp/$USER SINGULARITY_CACHEDIR=/tmp/$USER
mkdir -p "$SINGULARITY_TMPDIR"
singularity build --force --build-arg BASE_SIF="$BASE_SIF" --build-arg FEDAI="$FEDAI" --build-arg CODE="$CODE" \
    "$OUT" "$CODE/infra/lumi/fmtl_graph.def"
singularity exec "$OUT" bash -c '. /opt/venv/bin/activate && python -c "import torch, community, networkx, flwr_datasets, hydra, wandb; print(\"container ok\", torch.__version__)"'
ln -sfn "$OUT" "$PROJ/$USER/containers/fmtl-graph-latest.sif"
