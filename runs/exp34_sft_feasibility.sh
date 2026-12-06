#!/bin/bash

#SBATCH --job-name=RN-exp34-dry
#SBATCH --account=cs-433
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=exp34-dry-%j.log

set -euo pipefail
repo_dir="$HOME/projects/CS433-project2-LLM"
cd "$repo_dir"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export RAYON_NUM_THREADS="$OMP_NUM_THREADS"

required_files=(
    "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl"
    results/exp34_sft_token_census.json
)
for source in gsm8k mbpp tinygsm smoltalk; do
    required_files+=("$NANOCHAT_BASE_DIR/data/sft/$source/manifest.json")
    required_files+=("$NANOCHAT_BASE_DIR/data/sft/$source/train.jsonl")
done
for file in "${required_files[@]}"; do
    [[ -s "$file" ]] || { echo "Missing required file: $file" >&2; exit 1; }
done
[[ ! -e results/exp34_sft_feasibility.json ]] || {
    echo "Feasibility output already exists" >&2
    exit 1
}

python -u -m scripts.exp34_sft_dry_run \
    --census results/exp34_sft_token_census.json \
    --output results/exp34_sft_feasibility.json
