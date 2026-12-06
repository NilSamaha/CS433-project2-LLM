#!/bin/bash

#SBATCH --job-name=RN-exp34-census
#SBATCH --account=cs-433
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=exp34-census-%j.log

set -euo pipefail

repo_dir="$HOME/projects/CS433-project2-LLM"
cd "$repo_dir"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export RAYON_NUM_THREADS="$OMP_NUM_THREADS"

[[ -s "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl" ]] || { echo "Missing fixed tokenizer" >&2; exit 1; }
for name in gsm8k mbpp tinygsm smoltalk; do
    for file in manifest.json train.jsonl; do
        path="$NANOCHAT_BASE_DIR/data/sft/$name/$file"
        [[ -s "$path" ]] || { echo "Missing prepared training file: $path" >&2; exit 1; }
    done
done

result=results/exp34_sft_token_census.json
[[ ! -e "$result" ]] || { echo "Census already exists: $result" >&2; exit 1; }
python -u -m scripts.sft_token_census --output "$result"
echo "Census complete: $repo_dir/$result"
