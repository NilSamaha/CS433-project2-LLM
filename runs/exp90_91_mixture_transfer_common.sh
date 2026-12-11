#!/bin/bash
set -euo pipefail
[[ -n ${repo_dir:-} && -f "$repo_dir/scripts/exp90_91_mixture_transfer.py" ]] || {
    echo "Missing mixture-transfer repository/checker" >&2; exit 1;
}
cd "$repo_dir"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
export OMP_NUM_THREADS=1
source "$repo_dir/.venv/bin/activate"
case "$experiment" in
    90) base=d12_exp21_full_specialized_long; prefix=d12_exp90_exp21 ;;
    91) base=d12_exp05_specialized; prefix=d12_exp91_exp05 ;;
    92) base=d12_exp92_seed123_6000_base; prefix=d12_exp92_seed123_6000 ;;
    95) base=d12_exp82_seed123_base; prefix=d12_exp95_exp82_wd75 ;;
    *) echo "Unsupported mixture-transfer experiment" >&2; exit 2 ;;
esac
mkdir -p results
checker=(python -m scripts.exp90_91_mixture_transfer --experiment "$experiment" --base-dir "$NANOCHAT_BASE_DIR")
if [[ ${EXP90_91_PREFLIGHT_ONLY:-0} == 1 ]]; then
    "${checker[@]}" preflight
    exit 0
fi
"${checker[@]}" start
set -o noclobber
sft_tag=${prefix}_control_sft50
math_tag=${prefix}_math_rl_30m
code_tag=${prefix}_code_rl_2p5m
final_tag=${prefix}_final_math_rl_2p5m
parent_step=$("${checker[@]}" start-stage --kind sft)
expected_base_step=5040
if [[ $experiment == 92 ]]; then expected_base_step=6000; fi
[[ $parent_step == "$expected_base_step" ]] || { echo "Invalid base selector: $parent_step" >&2; exit 1; }
: > "results/$sft_tag.training.log"
warmdown_ratio=0.5
replay_arg=--replicate-exp83-control
if [[ $experiment == 95 ]]; then warmdown_ratio=0.75; replay_arg=; fi
python -u -m scripts.chat_sft --source=base --model-tag="$base" --model-step="$parent_step" \
    --output-tag="$sft_tag" --load-optimizer=1 --require-optimizer-state=1 \
    --num-iterations=50 --batch-size=512 --device-batch-size=32 --max-seq-len=1024 \
    --embedding-lr=0.3 --unembedding-lr=0.008 --matrix-lr=0.02 \
    --init-lr-frac=0.8 --warmup-ratio=0 --warmdown-ratio="$warmdown_ratio" --final-lr-frac=0 \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --eval-every=200 --eval-tokens=5242880 --val-every=0 --save-every=25 \
    --token-balanced-plan=results/exp83_sft_feasibility.json --token-balanced-candidate=Exp83Control \
    ${replay_arg:+"$replay_arg"} --prefix-audit-output="results/exp$experiment.sft_prefix.json" --run=dummy \
    2>&1 | tee -a "results/$sft_tag.training.log"
python -u -m scripts.evaluate --model "sft:$sft_tag:50" --output "results/$sft_tag.json"
step=$("${checker[@]}" finish-stage --kind sft)
[[ $step == 50 ]] || { echo "Invalid completed SFT selector: $step" >&2; exit 1; }
run_rl_stage() {
    local kind=$1 source=$2 parent=$3 tag=$4 math_tokens=$5 code_tokens=$6
    local parent_step completed
    parent_step=$("${checker[@]}" start-stage --kind "$kind")
    [[ $parent_step =~ ^[0-9]+$ ]] || { echo "Invalid parent selector: $parent_step" >&2; exit 1; }
    : > "results/$tag.training.log"
    python -u -m scripts.chat_rl --source="$source" --model-tag="$parent" --model-step="$parent_step" \
        --output-tag="$tag" --math-tokens="$math_tokens" --code-tokens="$code_tokens" --run=dummy \
        2>&1 | tee -a "results/$tag.training.log"
    python -u -m scripts.evaluate --model "rl:$tag" --output "results/$tag.json"
    completed=$("${checker[@]}" finish-stage --kind "$kind")
    [[ $completed =~ ^[0-9]+$ ]] || { echo "Invalid completed selector: $completed" >&2; exit 1; }
}
run_rl_stage math sft "$sft_tag" "$math_tag" 30000000 0
run_rl_stage code rl "$math_tag" "$code_tag" 0 2500000
run_rl_stage final_math rl "$code_tag" "$final_tag" 2500000 0
