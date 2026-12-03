#!/bin/bash

#SBATCH --job-name=RN-data05
#SBATCH --account=cs-433
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=prepare-exp05-%j.log

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export RAYON_NUM_THREADS="$SLURM_CPUS_PER_TASK"

source .venv/bin/activate

echo "=== SPECIALIZED DATA PREPARATION ==="

python -u -m scripts.prepare_data \
    --config configs/data/exp05_specialized.json

echo "=== STORAGE USAGE ==="

du -sh "$NANOCHAT_BASE_DIR"/*

echo "=== PREPARATION COMPLETE ==="