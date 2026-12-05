#!/bin/bash

#SBATCH --job-name=RN-prepare-rl
#SBATCH --account=cs-433
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=prepare-rl-%j.log

set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
[[ -d "$NANOCHAT_BASE_DIR" ]] || { echo "Data directory does not exist: $NANOCHAT_BASE_DIR" >&2; exit 1; }

source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export RAYON_NUM_THREADS="$OMP_NUM_THREADS"

python -u -m scripts.prepare_data --rl --num-workers="$OMP_NUM_THREADS"

for name in gsm8k tinygsm mbpp; do
    file="$NANOCHAT_BASE_DIR/data/rl/$name/manifest.json"
    [[ -s "$file" ]] || { echo "Missing RL manifest after preparation: $file" >&2; exit 1; }
done

echo "RL data preparation complete: $NANOCHAT_BASE_DIR/data/rl"
