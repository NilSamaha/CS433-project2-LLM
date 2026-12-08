#!/bin/bash
#SBATCH --job-name=RN-rl-rewards
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --output=rl-rewards-%j.log
set -euo pipefail

repo_dir="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
[[ -f "$repo_dir/README.md" && -f "$repo_dir/scripts/rl_reward_accessibility.py" ]] || {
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
case "$mode" in
    pilot) per_domain=32 ;;
    expanded) per_domain=128 ;;
    *) echo "DIAGNOSTIC_MODE must be pilot or expanded" >&2; exit 1 ;;
esac
for source in gsm8k tinygsm mbpp; do
    for name in manifest.json train.jsonl; do
        [[ -f "$NANOCHAT_BASE_DIR/data/rl/$source/$name" ]] || {
            echo "Missing RL training file: $source/$name" >&2; exit 1;
        }
    done
done
[[ -f results/exp34_sft_token_census.json ]] || { echo "Missing tokenizer census" >&2; exit 1; }
expected_hash=$(python -c 'import json; print(json.load(open("results/exp34_sft_token_census.json"))["tokenizer_sha256"])')
actual_hash=$(python -m scripts.rl_reward_accessibility tokenizer-hash)
[[ "$expected_hash" == "$actual_hash" ]] || { echo "Tokenizer hash mismatch" >&2; exit 1; }

tags=(
    d12_exp68_sft25_sft d12_exp73_sft40_sft d12_exp69_sft50_sft
    d12_exp74_sft60_sft d12_exp75_sft70_sft d12_exp48_code_heavy_long_sft
    d12_exp69_sft50_math_rl_30m d12_exp77_exp61_sft50_math_rl_30m
    d10_exp78_exp66_sft50_math_rl_30m
)
sources=(sft sft sft sft sft sft rl rl rl)
steps=(25 40 50 60 70 85 757 715 784)
parents=(
    base:d12_exp48_code_heavy_long_base:5040 base:d12_exp48_code_heavy_long_base:5040
    base:d12_exp48_code_heavy_long_base:5040 base:d12_exp48_code_heavy_long_base:5040
    base:d12_exp48_code_heavy_long_base:5040 base:d12_exp48_code_heavy_long_base:5040
    sft:d12_exp69_sft50_sft:50 sft:d12_exp77_exp61_sft50_sft:50
    sft:d10_exp78_exp66_sft50_sft:50
)
for i in "${!tags[@]}"; do
    [[ -f "results/${tags[i]}.json" ]] || { echo "Missing official result: ${tags[i]}" >&2; exit 1; }
    python -m scripts.rl_output_diagnostic check \
        --model "${sources[i]}:${tags[i]}:${steps[i]}" \
        --expected-parent "${parents[i]}" \
        --expected-tokenizer-sha256 "$expected_hash" \
        --expected-result "results/${tags[i]}.json"
done

run_id="${SLURM_JOB_ID:-local-$(date +%Y%m%d%H%M%S)}"
output_dir="$NANOCHAT_BASE_DIR/diagnostics/rl_rewards/${mode}-${run_id}"
mkdir -p "$(dirname "$output_dir")"
mkdir "$output_dir" # refuses to replace a prior panel or report
python -m scripts.rl_reward_accessibility plan \
    --per-domain "$per_domain" --seed 2026 --output "$output_dir/panel.json"
for i in "${!tags[@]}"; do
    python -m scripts.rl_reward_accessibility run \
        --panel "$output_dir/panel.json" \
        --model "${sources[i]}:${tags[i]}:${steps[i]}" \
        --expected-parent "${parents[i]}" \
        --expected-result "results/${tags[i]}.json" \
        --device-type=cuda --output "$output_dir/${tags[i]}.json"
done
for pair in '0 1 sft25_to40' '1 2 sft40_to50' '2 3 sft50_to60' \
            '3 4 sft60_to70' '4 5 sft70_to85' '2 6 exp69_sft_to_math'; do
    read -r before after label <<< "$pair"
    python -m scripts.rl_reward_accessibility compare \
        --before "$output_dir/${tags[before]}.json" \
        --after "$output_dir/${tags[after]}.json" \
        --output "$output_dir/${label}_paired.json"
done
echo "Reward diagnostic results: $output_dir"
