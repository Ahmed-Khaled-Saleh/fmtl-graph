#!/bin/bash -l
#SBATCH --account=project_2009050
#SBATCH --job-name=pilot-head-swap
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/project_2009050/expirements/fmtl-graph/slurm/%x_%j.out
#SBATCH --error=/scratch/project_2009050/expirements/fmtl-graph/slurm/%x_%j.err

# Head-swap pilot (mains/head_swap_pilot.py): 3 settings x anchor loss on/off = 6 runs in parallel on one GPU, 20 clients,
# ROUNDS rounds. Results: <root>/expirements/fmtl-graph/<data>_<partitioner>/pilot-head-swap/<time>_job_<id>/anchor<0|1>/
#   sbatch jobs/roihu/pilot/head_swap.sh           (ROUNDS=20 sbatch ... for a shorter run)
set -uo pipefail
ROOT=/scratch/project_2009050
CODE=${CODE:-/projappl/project_2009050/fmtl-graph}
VENV=${VENV:-$ROOT/$USER/venvs/fmtl-graph}
ROUNDS=${ROUNDS:-30}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$ROOT/datasets/hf} HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} WANDB_MODE=disabled
module --force purge
module load python-pytorch/2.10
. "$VENV/bin/activate"
cd "$CODE"
STAMP=$(date +%Y-%m-%d_%H-%M-%S)_job_${SLURM_JOB_ID:-local}
pids=()
for setting in "cifar10 pathological" "cifar10 dirichlet" "mnist_rotated_batched rotated"; do
    set -- $setting
    for anchor in 1 0; do
        out=$ROOT/expirements/fmtl-graph/$1_$2/pilot-head-swap/$STAMP/anchor$anchor
        mkdir -p "$out"
        python mains/head_swap_pilot.py --data "$1" --partitioner "$2" --anchor $anchor --rounds "$ROUNDS" \
            --server roihu --out "$out" > "$out/run.log" 2>&1 &
        pids+=($!)
        echo "$1 $2 anchor=$anchor -> $out"
    done
done
failed=0; for pid in "${pids[@]}"; do wait "$pid" || failed=$((failed + 1)); done
echo "$failed of ${#pids[@]} runs failed"
[ "$failed" -eq 0 ]
