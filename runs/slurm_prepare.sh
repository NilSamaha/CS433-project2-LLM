#!/bin/bash

#SBATCH --job-name=RN-prepare
#SBATCH --account=cs-433
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=prepare-%j.log

set -euo pipefail

cd "$HOME/projects/CS433-project2-LLM"

export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export RAYON_NUM_THREADS="$SLURM_CPUS_PER_TASK"

mkdir -p "$NANOCHAT_BASE_DIR"

source .venv/bin/activate

echo "=== DATA PREPARATION ==="

python -u -m scripts.prepare_data \
    --config configs/data/baseline.json

echo "=== TOKENIZER TRAINING ==="

python -u -m scripts.tok_train

echo "=== STORAGE USAGE ==="

du -sh "$NANOCHAT_BASE_DIR"/*

echo "=== PREPARATION COMPLETE ==="
