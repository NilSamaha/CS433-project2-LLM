#!/bin/bash
#SBATCH --job-name=RN-rl-output
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=rl-output-%j.log
set -euo pipefail

repo_dir="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
[[ -f "$repo_dir/README.md" && -f "$repo_dir/scripts/rl_output_diagnostic.py" ]] || {
    echo "Invalid repository or missing diagnostic: $repo_dir" >&2; exit 1;
}
if [[ "${DIAGNOSTIC_PATH_CHECK_ONLY:-0}" == 1 ]]; then
    echo "Resolved diagnostic repository: $repo_dir"
    exit 0
fi
cd "$repo_dir"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"

mode="${DIAGNOSTIC_MODE:-pilot}"
[[ "$mode" == pilot || "$mode" == full ]] || { echo "DIAGNOSTIC_MODE must be pilot or full" >&2; exit 1; }
[[ -f data/val/math_val.jsonl && -f data/val/code_val.jsonl ]] || { echo "Missing official validation suite" >&2; exit 1; }
[[ -f results/exp34_sft_token_census.json ]] || { echo "Missing tokenizer fingerprint census" >&2; exit 1; }
tokenizer_hash=$(python -c 'import json; print(json.load(open("results/exp34_sft_token_census.json"))["tokenizer_sha256"])')
tags=(
    d12_exp69_sft50_math_rl_30m d12_exp69_sft50_code_rl_5m
    d12_exp77_exp61_sft50_math_rl_30m d12_exp77_exp61_sft50_code_rl_5m
    d10_exp78_exp66_sft50_math_rl_30m d10_exp78_exp66_sft50_code_rl_5m
)
steps=(757 105 715 67 784 109)
parents=(
    sft:d12_exp69_sft50_sft:50 rl:d12_exp69_sft50_math_rl_30m:757
    sft:d12_exp77_exp61_sft50_sft:50 rl:d12_exp77_exp61_sft50_math_rl_30m:715
    sft:d10_exp78_exp66_sft50_sft:50 rl:d10_exp78_exp66_sft50_math_rl_30m:784
)

# Complete all identity and ledger checks before running any inference.
for i in "${!tags[@]}"; do
    [[ -f "results/${tags[i]}.json" ]] || { echo "Missing official result for ${tags[i]}" >&2; exit 1; }
    python -m scripts.rl_output_diagnostic check \
        --model "rl:${tags[i]}:${steps[i]}" \
        --expected-parent "${parents[i]}" \
        --expected-tokenizer-sha256 "$tokenizer_hash" \
        --expected-result "results/${tags[i]}.json"
done

run_id="${SLURM_JOB_ID:-local-$(date +%Y%m%d%H%M%S)}"
output_dir="$NANOCHAT_BASE_DIR/diagnostics/rl_outputs/${mode}-${run_id}"
mkdir -p "$(dirname "$output_dir")"
mkdir "$output_dir" # refuse to reuse an existing diagnostic directory
pilot_args=()
if [[ "$mode" == pilot ]]; then
    pilot_args=(--pilot-per-subset=8 --pilot-seed=2026)
fi
for i in "${!tags[@]}"; do
    python -m scripts.rl_output_diagnostic capture \
        --model "rl:${tags[i]}:${steps[i]}" \
        --expected-parent "${parents[i]}" \
        --expected-tokenizer-sha256 "$tokenizer_hash" \
        --expected-result "results/${tags[i]}.json" \
        --device-type=cuda --batch-size=256 "${pilot_args[@]}" \
        --output-prefix "$output_dir/${tags[i]}"
done

for pair in '0 1 exp69' '2 3 exp77' '4 5 exp78'; do
    read -r before after label <<< "$pair"
    python -m scripts.rl_output_diagnostic compare \
        --before "$output_dir/${tags[before]}.records.jsonl" \
        --after "$output_dir/${tags[after]}.records.jsonl" \
        --output "$output_dir/${label}_paired.json"
done
echo "Diagnostic results: $output_dir"
