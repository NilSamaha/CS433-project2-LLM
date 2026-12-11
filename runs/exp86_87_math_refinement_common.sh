#!/bin/bash
set -euo pipefail
[[ -n ${repo_dir:-} && -f "$repo_dir/scripts/exp86_87_math_refinement.py" ]] || {
    echo "Missing final-math refinement repository or checker" >&2; exit 1;
}
cd "$repo_dir"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"
math_tokens=2500000
code_tokens=0
case "$experiment" in
    86) tag=d12_exp86_exp84_math_rl_2p5m; parent_tag=d12_exp84_exp83control_code_rl_2p5m ;;
    87) tag=d12_exp87_exp83control_math_rl_2p5m; parent_tag=d12_exp83_control_code_rl_5m ;;
    88) tag=d12_exp88_exp85_math_rl_2p5m; parent_tag=d12_exp85_exp83control_code_rl_7p5m ;;
    93) tag=d12_exp93_exp86_code_rl_1m; parent_tag=d12_exp86_exp84_math_rl_2p5m; math_tokens=0; code_tokens=1000000 ;;
    94) tag=d12_exp94_exp86_math_rl_1m; parent_tag=d12_exp86_exp84_math_rl_2p5m; math_tokens=1000000 ;;
    *) echo "Unsupported experiment: $experiment" >&2; exit 2 ;;
esac
mkdir -p results
if [[ ${EXP86_87_PREFLIGHT_ONLY:-0} == 1 ]]; then
    python -m scripts.exp86_87_math_refinement preflight --experiment "$experiment" --base-dir "$NANOCHAT_BASE_DIR"
    exit 0
fi
parent_step=$(python -m scripts.exp86_87_math_refinement start --experiment "$experiment" --base-dir "$NANOCHAT_BASE_DIR")
[[ $parent_step =~ ^[0-9]+$ ]] || { echo "Invalid parent selector output: $parent_step" >&2; exit 1; }
set -o noclobber
: > "results/$tag.training.log"
python -u -m scripts.chat_rl --source=rl --model-tag="$parent_tag" --model-step="$parent_step" \
    --output-tag="$tag" --math-tokens="$math_tokens" --code-tokens="$code_tokens" --run=dummy \
    2>&1 | tee -a "results/$tag.training.log"
python -u -m scripts.evaluate --model "rl:$tag" --output "results/$tag.json"
python -m scripts.exp86_87_math_refinement finish --experiment "$experiment" --base-dir "$NANOCHAT_BASE_DIR"
