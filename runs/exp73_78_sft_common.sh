#!/bin/bash
# Independent SFT-duration runs from existing base checkpoints, then fixed math/code RL.
set -euo pipefail
[[ -n ${repo_dir:-} && -f "$repo_dir/README.md" && -f "$repo_dir/runs/exp73_78_sft_common.sh" ]] || {
    echo "Invalid repository path: ${repo_dir:-unset}" >&2; exit 1
}
cd "$repo_dir"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"

case "$exp" in
    73) base_tag=d12_exp48_code_heavy_long_base; base_step=5040; sft_steps=40; parent_result=d12_exp48_code_heavy_long_sft ;;
    74) base_tag=d12_exp48_code_heavy_long_base; base_step=5040; sft_steps=60; parent_result=d12_exp48_code_heavy_long_sft ;;
    75) base_tag=d12_exp48_code_heavy_long_base; base_step=5040; sft_steps=70; parent_result=d12_exp48_code_heavy_long_sft ;;
    77) base_tag=d12_exp61_code_heavy_7000_base; base_step=7000; sft_steps=50; parent_result="$base_tag" ;;
    78) base_tag=d10_exp66_code_heavy_compute_matched_base; base_step=7894; sft_steps=50; parent_result="$base_tag" ;;
    *) echo "Unsupported experiment: $exp" >&2; exit 1 ;;
esac
sft_tag="${tag_prefix}_sft"
math_tag="${tag_prefix}_math_rl_30m"
code_tag="${tag_prefix}_code_rl_5m"
base_checkpoint="$NANOCHAT_BASE_DIR/base_checkpoints/$base_tag"
required_files=(
    "scripts/exp73_78_budget.py" "results/$parent_result.json"
    "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl"
    "$NANOCHAT_BASE_DIR/tokenizer/token_bytes.pt"
    "$base_checkpoint/model_$(printf '%06d' "$base_step").pt"
    "$base_checkpoint/meta_$(printf '%06d' "$base_step").json"
    "$base_checkpoint/optim_$(printf '%06d' "$base_step")_rank0.pt"
)
for tag in d12_exp69_sft50_sft d12_exp69_sft50_math_rl_30m d12_exp69_sft50_code_rl_5m \
           d12_exp61_code_heavy_7000_sft d12_exp61_code_heavy_7000_math_rl_30m \
           d12_exp61_code_heavy_7000_code_rl_5m \
           d10_exp66_code_heavy_compute_matched_sft \
           d10_exp66_code_heavy_compute_matched_math_rl_30m \
           d10_exp66_code_heavy_compute_matched_code_rl_5m; do
    required_files+=("results/$tag.json")
done
for source in finemath codeparrot; do
    required_files+=("$NANOCHAT_BASE_DIR/data/$source/manifest.json")
done
for source in gsm8k mbpp tinygsm smoltalk; do
    required_files+=("$NANOCHAT_BASE_DIR/data/sft/$source/manifest.json")
    required_files+=("$NANOCHAT_BASE_DIR/data/sft/$source/train.jsonl")
done
for source in gsm8k tinygsm mbpp; do
    required_files+=("$NANOCHAT_BASE_DIR/data/rl/$source/manifest.json")
    required_files+=("$NANOCHAT_BASE_DIR/data/rl/$source/train.jsonl")
done
for file in "${required_files[@]}"; do
    [[ -s "$file" ]] || { echo "Missing required file: $file" >&2; exit 1; }
done
for tag in "$sft_tag" "$math_tag" "$code_tag"; do
    [[ ! -e "results/$tag.json" ]] || { echo "Result already exists: results/$tag.json" >&2; exit 1; }
done
for target in "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$sft_tag" \
              "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$math_tag" \
              "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$code_tag"; do
    [[ ! -e "$target" ]] || { echo "Checkpoint target already exists: $target" >&2; exit 1; }
done
python -m scripts.exp73_78_budget preflight "$exp"
python -m scripts.exp73_78_budget base "$exp" "$NANOCHAT_BASE_DIR"

verify_stage() {
    python -m scripts.exp73_78_budget stage "$exp" "$NANOCHAT_BASE_DIR" \
        "$1" "$2" "$3" "$4"
}

mkdir -p results
python -u -m scripts.chat_sft \
    --source=base --model-tag="$base_tag" --model-step="$base_step" \
    --load-optimizer=1 \
    --output-tag="$sft_tag" --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --num-iterations="$sft_steps" --batch-size=512 --device-batch-size=32 \
    --val-every=0 --save-every=25 --run=dummy
python -u -m scripts.evaluate --model "sft:$sft_tag:$sft_steps" --output "results/$sft_tag.json"
sft_step=$(verify_stage sft "$sft_tag" "base:$base_tag:$base_step" "$sft_steps")

python -u -m scripts.chat_rl --source=sft --model-tag="$sft_tag" \
    --model-step="$sft_step" --output-tag="$math_tag" \
    --math-tokens=30000000 --code-tokens=0 --run=dummy
python -u -m scripts.evaluate --model "rl:$math_tag" --output "results/$math_tag.json"
math_step=$(verify_stage math "$math_tag" "sft:$sft_tag:$sft_step" any)

python -u -m scripts.chat_rl --source=rl --model-tag="$math_tag" \
    --model-step="$math_step" --output-tag="$code_tag" \
    --math-tokens=0 --code-tokens=5000000 --run=dummy
python -u -m scripts.evaluate --model "rl:$code_tag" --output "results/$code_tag.json"
verify_stage code "$code_tag" "rl:$math_tag:$math_step" any
