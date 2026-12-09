#!/bin/bash
# Continue only the completed Exp83 arm's 5M code RL stage after full lineage checks.
set -euo pipefail
[[ -n ${repo_dir:-} && -f "$repo_dir/README.md" && -f "$repo_dir/scripts/exp83_refinement.py" ]] || {
    echo "Invalid Exp83 repository: ${repo_dir:-unset}" >&2; exit 1;
}
cd "$repo_dir"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"

if [[ $candidate == Exp83Control ]]; then
    math_tag=d12_exp83_control_math_rl_30m
    math_step=772
    code_tag=d12_exp83_control_code_rl_5m
else
    math_tag=d12_exp83_treatment_math_rl_30m
    math_step=764
    code_tag=d12_exp83_treatment_code_rl_5m
fi
for file in results/exp83_sft_feasibility.json \
            "results/$math_tag.json" \
            "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$math_tag/model_$(printf '%06d' "$math_step").pt" \
            "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$math_tag/meta_$(printf '%06d' "$math_step").json"; do
    [[ -s "$file" ]] || { echo "Missing completed Exp83 input: $file" >&2; exit 1; }
done
[[ ! -e "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$code_tag" && ! -e "results/$code_tag.json" ]] || {
    echo "Existing code-RL output for $code_tag; refusing to overwrite" >&2; exit 1;
}
python -m scripts.exp83_refinement continuation --base-dir "$NANOCHAT_BASE_DIR" --candidate "$candidate"
if [[ ${EXP83_CONTINUE_PREFLIGHT_ONLY:-0} == 1 ]]; then exit 0; fi

python -u -m scripts.chat_rl --source=rl --model-tag="$math_tag" --model-step="$math_step" \
    --output-tag="$code_tag" --math-tokens=0 --code-tokens=5000000 --run=dummy
python -u -m scripts.evaluate --model "rl:$code_tag" --output "results/$code_tag.json"
python -m scripts.exp83_refinement stage --base-dir "$NANOCHAT_BASE_DIR" --candidate "$candidate" --kind=code
