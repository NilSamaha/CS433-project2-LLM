#!/bin/bash

#SBATCH --job-name=RN-exp23c
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=exp23c-%j.log

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"

source_checkpoint="$NANOCHAT_BASE_DIR/chatsft_checkpoints/d12_exp05_specialized"
output_tag=d12_exp23c_combined_rl
target_checkpoint="$NANOCHAT_BASE_DIR/chatrl_checkpoints/$output_tag"
result_file="results/$output_tag.json"

for file in "$source_checkpoint/model_000085.pt" "$source_checkpoint/meta_000085.json" \
            "$NANOCHAT_BASE_DIR/data/rl/gsm8k/manifest.json" \
            "$NANOCHAT_BASE_DIR/data/rl/tinygsm/manifest.json" \
            "$NANOCHAT_BASE_DIR/data/rl/mbpp/manifest.json"; do
    [[ -f "$file" ]] || { echo "Missing required file: $file" >&2; exit 1; }
done
[[ ! -e "$target_checkpoint" ]] || { echo "Checkpoint target already exists: $target_checkpoint" >&2; exit 1; }
[[ ! -e "$result_file" ]] || { echo "Result already exists: $result_file" >&2; exit 1; }
mkdir -p results

python -u -m scripts.chat_rl \
    --source=sft \
    --model-tag=d12_exp05_specialized \
    --model-step=85 \
    --output-tag="$output_tag" \
    --math-tokens=10000000 \
    --code-tokens=10000000 \
    --run=dummy

python -u -m scripts.evaluate \
    --model "rl:$output_tag" \
    --output "$result_file"
