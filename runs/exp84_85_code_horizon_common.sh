#!/bin/bash
set -euo pipefail
[[ -n ${repo_dir:-} && -f "$repo_dir/scripts/exp84_85_code_horizon.py" ]] || {
    echo "Missing Exp84/85 repository or guard" >&2; exit 1;
}
cd "$repo_dir"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"
case "$experiment" in
    84) tag=d12_exp84_exp83control_code_rl_2p5m; code_tokens=2500000 ;;
    85) tag=d12_exp85_exp83control_code_rl_7p5m; code_tokens=7500000 ;;
    *) echo "Unsupported experiment: $experiment" >&2; exit 2 ;;
esac
mkdir -p results
if [[ ${EXP84_85_PREFLIGHT_ONLY:-0} == 1 ]]; then
    python -m scripts.exp84_85_code_horizon preflight --experiment "$experiment" --base-dir "$NANOCHAT_BASE_DIR"
    exit 0
fi
python -m scripts.exp84_85_code_horizon start --experiment "$experiment" --base-dir "$NANOCHAT_BASE_DIR"
# noclobber preserves any concurrent or pre-existing training log; pipefail stops
# evaluation if either the official trainer or tee fails. Rewards are printed by
# the unchanged trainer, with realized tokens and updates in checkpoint metadata.
set -o noclobber
: > "results/$tag.training.log"
python -u -m scripts.chat_rl --source=rl --model-tag=d12_exp83_control_math_rl_30m --model-step=772 \
    --output-tag="$tag" --math-tokens=0 --code-tokens="$code_tokens" --run=dummy \
    2>&1 | tee -a "results/$tag.training.log"
python -u -m scripts.evaluate --model "rl:$tag" --output "results/$tag.json"
python -m scripts.exp84_85_code_horizon finish --experiment "$experiment" --base-dir "$NANOCHAT_BASE_DIR"
