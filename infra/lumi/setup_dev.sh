#!/bin/bash -l
# Lumi environment for the fmtl-graph experiments. Run on a login node (it needs internet), after build.sh:
#   bash infra/lumi/setup_dev.sh
# 1. clones fedai next to this repo, if it is not there yet;
# 2. creates a thin venv layered over the container and installs fedai in editable mode (--no-deps: the
#    dependencies are in the container);
# 3. downloads the paper's datasets into the shared Hugging Face cache.
# Re-run after rebuilding the container (it recreates the venv). A `git pull` in fedai needs no re-run.
set -euo pipefail
PROJ=${PROJ:-/scratch/project_462001387}
APPL=${APPL:-/projappl/project_462001387}
CODE=${CODE:-$APPL/fmtl-graph}
FEDAI=${FEDAI:-$APPL/fedai}
SIF=${SIF:-$PROJ/$USER/containers/fmtl-graph-latest.sif}
VENV=${VENV:-$PROJ/$USER/venvs/fmtl-graph}
# The datasets (Arrow cache) live in <root>/datasets/hf. HF_HOME (token, hub and model cache) is left as you set it.
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$PROJ/datasets/hf}

[ -d "$FEDAI" ] || git clone https://github.com/Ahmed-Khaled-Saleh/fedai.git "$FEDAI"
mkdir -p "$(dirname "$VENV")" "$HF_DATASETS_CACHE" "$PROJ/expirements/fmtl-graph/slurm/runs"

module purge
module load Local-LAIF lumi-aif-singularity-bindings
singularity exec -B "$PROJ,$APPL" --env HF_DATASETS_CACHE="$HF_DATASETS_CACHE" "$SIF" bash -s "$CODE" "$FEDAI" "$VENV" <<'IN'
set -euo pipefail
CODE=$1 FEDAI=$2 VENV=$3
# A venv created from /opt/venv's python with --system-site-packages would only see /usr's packages,
# not /opt/venv's, so link /opt/venv's site-packages in explicitly with a .pth file
rm -rf "$VENV"
/opt/venv/bin/python -m venv "$VENV"
PARENT=$(/opt/venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
OWN=$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
echo "$PARENT" > "$OWN/_lumi_container.pth"
. "$VENV/bin/activate"
pip install --no-deps -e "$FEDAI"
python "$CODE/infra/prefetch_datasets.py"
python -c "import fedai, torch; from fedai.servers.sfmtl import SFMTLServer; print('venv ok', fedai.__file__, torch.__version__)"
IN
