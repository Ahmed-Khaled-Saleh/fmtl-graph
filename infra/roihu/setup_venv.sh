#!/bin/bash
# Roihu environment for the fmtl-graph experiments. Run once on a login node (it needs internet):
#   bash infra/roihu/setup_venv.sh
# 1. clones fedai (the library with all the methods) next to this repo, if it is not there yet;
# 2. creates a venv on the cluster PyTorch module and installs fedai in editable mode with its dependencies
#    (read from fedai's pyproject.toml; torch and torchvision come from the module);
# 3. downloads the paper's datasets into the shared Hugging Face cache.
# Re-run after a change to fedai's dependencies (it recreates the venv). A `git pull` in fedai needs no re-run.
set -euo pipefail
APPL=/projappl/project_2009050
ROOT=/scratch/project_2009050
CODE=${CODE:-$APPL/fmtl-graph}
FEDAI=${FEDAI:-$APPL/fedai}
VENV=${VENV:-$ROOT/$USER/venvs/fmtl-graph}
# The datasets (Arrow cache) live in <root>/datasets/hf. HF_HOME (token, hub and model cache) is left as you set it.
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$ROOT/datasets/hf}

[ -d "$FEDAI" ] || git clone https://github.com/Ahmed-Khaled-Saleh/fedai.git "$FEDAI"

module --force purge
module load python-pytorch/2.10
mkdir -p "$(dirname "$VENV")" "$HF_DATASETS_CACHE" "$ROOT/expirements/fmtl-graph/slurm/runs"
rm -rf "$VENV"
python -m venv --system-site-packages "$VENV"
. "$VENV/bin/activate"
python -m pip install --upgrade pip
python "$CODE/infra/requirements.py" "$FEDAI/pyproject.toml" > "$VENV/fedai-requirements.txt"
cat "$VENV/fedai-requirements.txt"
python -m pip install -r "$VENV/fedai-requirements.txt"
python -m pip install --no-deps -e "$FEDAI"

python "$CODE/infra/prefetch_datasets.py"
python -c "import fedai, torch, community, flwr_datasets; from fedai.servers.sfmtl import SFMTLServer; print('Roihu ok', fedai.__file__, torch.__version__)"
