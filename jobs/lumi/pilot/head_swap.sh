#!/bin/bash -l
#SBATCH --account=project_462001387
#SBATCH --job-name=pilot-head-swap
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/project_462001387/expirements/fmtl-graph/slurm/%x_%j.out
#SBATCH --error=/scratch/project_462001387/expirements/fmtl-graph/slurm/%x_%j.err

# Head-swap pilot (mains/head_swap_pilot.py): 3 settings x anchor loss on/off = 6 runs in parallel on one GCD, 20 clients,
# ROUNDS rounds. Results: <root>/expirements/fmtl-graph/<data>_<partitioner>/pilot-head-swap/<time>_job_<id>/anchor<0|1>/
#   sbatch jobs/lumi/pilot/head_swap.sh            (ROUNDS=20 sbatch ... for a shorter run)
set -uo pipefail
PROJ=/scratch/project_462001387
APPL=/projappl/project_462001387
CODE=${CODE:-$APPL/fmtl-graph}
SIF=${SIF:-$PROJ/$USER/containers/fmtl-graph-latest.sif}
VENV=${VENV:-$PROJ/$USER/venvs/fmtl-graph}
ROUNDS=${ROUNDS:-30}
export SINGULARITYENV_HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$PROJ/datasets/hf}
export SINGULARITYENV_HF_DATASETS_OFFLINE=1 SINGULARITYENV_HF_HUB_OFFLINE=1 SINGULARITYENV_OMP_NUM_THREADS=1
export SINGULARITYENV_WANDB_MODE=disabled
module purge
module load Local-LAIF lumi-aif-singularity-bindings
cd "$CODE"
STAMP=$(date +%Y-%m-%d_%H-%M-%S)_job_${SLURM_JOB_ID:-local}
pids=()
for setting in "cifar10 pathological" "cifar10 dirichlet" "mnist_rotated_batched rotated"; do
    set -- $setting
    for anchor in 1 0; do
        out=$PROJ/expirements/fmtl-graph/$1_$2/pilot-head-swap/$STAMP/anchor$anchor
        mkdir -p "$out" "$out/miopen"
        # one MIOpen cache per run: runs sharing the GPU must not lock each other's database
        SINGULARITYENV_MIOPEN_USER_DB_PATH="$out/miopen" SINGULARITYENV_MIOPEN_CUSTOM_CACHE_DIR="$out/miopen" \
        singularity exec -B "$PROJ,$APPL" "$SIF" "$VENV/bin/python" mains/head_swap_pilot.py --data "$1" \
            --partitioner "$2" --anchor $anchor --rounds "$ROUNDS" --server lumi --out "$out" > "$out/run.log" 2>&1 &
        pids+=($!)
        echo "$1 $2 anchor=$anchor -> $out"
    done
done
failed=0; for pid in "${pids[@]}"; do wait "$pid" || failed=$((failed + 1)); done
echo "$failed of ${#pids[@]} runs failed"
[ "$failed" -eq 0 ]
