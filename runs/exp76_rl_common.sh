#!/bin/bash
# Additional code RL from Exp69's evaluated intermediate code checkpoint.
set -euo pipefail
[[ -n ${repo_dir:-} && -f "$repo_dir/README.md" && -f "$repo_dir/runs/exp76_rl_common.sh" ]] || {
    echo "Invalid repository path: ${repo_dir:-unset}" >&2; exit 1
}
cd "$repo_dir"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"
source_tag=d12_exp69_sft50_code_rl_5m
output_tag=d12_exp76_exp69_code_rl_2p5m
source_checkpoint="$NANOCHAT_BASE_DIR/chatrl_checkpoints/$source_tag"
target_checkpoint="$NANOCHAT_BASE_DIR/chatrl_checkpoints/$output_tag"
result_file="results/$output_tag.json"
required_files=(
    "scripts/exp73_78_budget.py"
    "results/$source_tag.json"
    "results/d12_exp69_sft50_sft.json"
    "results/d12_exp69_sft50_math_rl_30m.json"
    "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl"
    "$NANOCHAT_BASE_DIR/tokenizer/token_bytes.pt"
)
for source in tinygsm mbpp; do
    required_files+=("$NANOCHAT_BASE_DIR/data/rl/$source/manifest.json")
    required_files+=("$NANOCHAT_BASE_DIR/data/rl/$source/train.jsonl")
done
for file in "${required_files[@]}"; do
    [[ -s "$file" ]] || { echo "Missing required file: $file" >&2; exit 1; }
done
[[ -d "$source_checkpoint" ]] || { echo "Missing parent checkpoint: $source_checkpoint" >&2; exit 1; }
for target in "$target_checkpoint" "$result_file"; do
    [[ ! -e "$target" ]] || { echo "Output already exists: $target" >&2; exit 1; }
done
python -m scripts.exp73_78_budget preflight 76
parent_step=$(python -m scripts.exp73_78_budget code69 "$NANOCHAT_BASE_DIR")

python -u -m scripts.chat_rl --source=rl --model-tag="$source_tag" \
    --model-step="$parent_step" --output-tag="$output_tag" \
    --math-tokens=0 --code-tokens=2500000 --run=dummy
python -u -m scripts.evaluate --model "rl:$output_tag" --output "$result_file"
python -m scripts.exp73_78_budget stage 76 "$NANOCHAT_BASE_DIR" code "$output_tag" \
    "rl:$source_tag:$parent_step" any
