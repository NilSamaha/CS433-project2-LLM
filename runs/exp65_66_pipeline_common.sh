#!/bin/bash
# Shared from-scratch pretraining, SFT and three separate fixed RL stages.
set -euo pipefail
[[ -n ${repo_dir:-} && -f "$repo_dir/README.md" && -f "$repo_dir/runs/exp65_66_pipeline_common.sh" ]] || {
    echo "Invalid repository path: ${repo_dir:-unset}" >&2
    exit 1
}
cd "$repo_dir"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"

[[ ( "$depth" == 8 && "$width" == 512 && "$pretrain_steps" == 13195 ) ||
   ( "$depth" == 10 && "$width" == 640 && "$pretrain_steps" == 7894 ) ]] || {
    echo "Unsupported architecture or pretraining horizon: d${depth:-unset}/${width:-unset}, ${pretrain_steps:-unset}" >&2
    exit 1
}
base_tag="$tag_prefix"_base
sft_tag="$tag_prefix"_sft
math_tag="$tag_prefix"_math_rl_30m
code_tag="$tag_prefix"_code_rl_5m
final_tag="$tag_prefix"_final_math_rl_5m
mixture=configs/mixtures/exp20_code_heavy.json
required_files=(
    "$mixture"
    "scripts/exp65_66_budget.py"
    "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl"
    "$NANOCHAT_BASE_DIR/tokenizer/token_bytes.pt"
    "$NANOCHAT_BASE_DIR/data/finemath/manifest.json"
    "$NANOCHAT_BASE_DIR/data/codeparrot/manifest.json"
    "results/d12_exp48_code_heavy_long_rl.json"
    "results/d12_exp58_exp48_code_rl_5m.json"
    "results/d12_exp59_exp58_math_rl_5m.json"
)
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
for tag in "$base_tag" "$sft_tag" "$math_tag" "$code_tag" "$final_tag"; do
    [[ ! -e "results/$tag.json" ]] || { echo "Result already exists: results/$tag.json" >&2; exit 1; }
done
for target in "$NANOCHAT_BASE_DIR/base_checkpoints/$base_tag" \
              "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$sft_tag" \
              "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$math_tag" \
              "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$code_tag" \
              "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$final_tag"; do
    [[ ! -e "$target" ]] || { echo "Checkpoint target already exists: $target" >&2; exit 1; }
done
python -m scripts.exp65_66_budget preflight "$mixture" "$depth" "$width" "$pretrain_steps" 512 32

verify_stage() {
    python -m scripts.exp65_66_budget verify "$1" "$2" "$3" "$4" \
        "$5" "$6" "$7" "$8" "$NANOCHAT_BASE_DIR" "$depth" "$width" "$pretrain_steps"
}

mkdir -p results
python -u -m scripts.base_train \
    --depth="$depth" --aspect-ratio=64 --head-dim=128 --max-seq-len=1024 \
    --window-pattern=L --mixture="$mixture" --num-iterations="$pretrain_steps" \
    --batch-size=512 --device-batch-size=32 --log-packed-source-tokens \
    --model-tag="$base_tag" --run=dummy
python -u -m scripts.evaluate --model "base:$base_tag:$pretrain_steps" --output "results/$base_tag.json"
base_step=$(verify_stage base "$base_tag" none "$pretrain_steps" 1 1 1 1)

python -u -m scripts.chat_sft \
    --source=base --model-tag="$base_tag" --model-step="$base_step" \
    --output-tag="$sft_tag" --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --num-iterations=85 --batch-size=512 --device-batch-size=32 \
    --val-every=0 --save-every=25 --run=dummy
python -u -m scripts.evaluate --model "sft:$sft_tag:85" --output "results/$sft_tag.json"
sft_step=$(verify_stage sft "$sft_tag" "base:$base_tag:$base_step" 85 0 1 1 1)

python -u -m scripts.chat_rl --source=sft --model-tag="$sft_tag" \
    --model-step="$sft_step" --output-tag="$math_tag" \
    --math-tokens=30000000 --code-tokens=0 --run=dummy
python -u -m scripts.evaluate --model "rl:$math_tag" --output "results/$math_tag.json"
math_step=$(verify_stage rl "$math_tag" "sft:$sft_tag:$sft_step" any 0 0 1 1)

python -u -m scripts.chat_rl --source=rl --model-tag="$math_tag" \
    --model-step="$math_step" --output-tag="$code_tag" \
    --math-tokens=0 --code-tokens=5000000 --run=dummy
python -u -m scripts.evaluate --model "rl:$code_tag" --output "results/$code_tag.json"
code_step=$(verify_stage rl "$code_tag" "rl:$math_tag:$math_step" any 0 0 0 1)

python -u -m scripts.chat_rl --source=rl --model-tag="$code_tag" \
    --model-step="$code_step" --output-tag="$final_tag" \
    --math-tokens=5000000 --code-tokens=0 --run=dummy
python -u -m scripts.evaluate --model "rl:$final_tag" --output "results/$final_tag.json"
verify_stage rl "$final_tag" "rl:$code_tag:$code_step" any 0 0 0 0
