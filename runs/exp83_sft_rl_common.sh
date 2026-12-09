#!/bin/bash
# Shared Exp83 training path; execute only after CPU feasibility and user authorization.
set -euo pipefail
[[ -n ${repo_dir:-} && -f "$repo_dir/README.md" && -f "$repo_dir/scripts/exp83_refinement.py" ]] || {
    echo "Invalid Exp83 repository: ${repo_dir:-unset}" >&2; exit 1;
}
cd "$repo_dir"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"

if [[ $candidate == Exp83Control ]]; then
    sft_tag=d12_exp83_control_sft50
    math_tag=d12_exp83_control_math_rl_30m
    code_tag=d12_exp83_control_code_rl_5m
else
    sft_tag=d12_exp83_treatment_sft50
    math_tag=d12_exp83_treatment_math_rl_30m
    code_tag=d12_exp83_treatment_code_rl_5m
fi
plan=results/exp83_sft_feasibility.json
for file in "$plan" "results/d12_exp82_seed123_sft50.prefix_audit.json" \
            "$NANOCHAT_BASE_DIR/base_checkpoints/d12_exp82_seed123_base/model_005040.pt" \
            "$NANOCHAT_BASE_DIR/base_checkpoints/d12_exp82_seed123_base/meta_005040.json" \
            "$NANOCHAT_BASE_DIR/base_checkpoints/d12_exp82_seed123_base/optim_005040_rank0.pt"; do
    [[ -s "$file" ]] || { echo "Missing Exp83 input: $file" >&2; exit 1; }
done
for tag in "$sft_tag" "$math_tag" "$code_tag"; do
    [[ ! -e "results/$tag.json" ]] || { echo "Existing Exp83 result: $tag" >&2; exit 1; }
done
python -m scripts.exp83_refinement preflight --base-dir "$NANOCHAT_BASE_DIR" --candidate "$candidate"
if [[ ${EXP83_PREFLIGHT_ONLY:-0} == 1 ]]; then exit 0; fi

python -u -m scripts.chat_sft \
    --source=base --model-tag=d12_exp82_seed123_base --model-step=5040 \
    --load-optimizer=1 --require-optimizer-state=1 --output-tag="$sft_tag" \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --num-iterations=50 --batch-size=512 --device-batch-size=32 \
    --token-balanced-plan="$plan" --token-balanced-candidate="$candidate" \
    --val-every=0 --save-every=25 --run=dummy
python -u -m scripts.evaluate --model "sft:$sft_tag:50" --output "results/$sft_tag.json"
python -m scripts.exp83_refinement stage --base-dir "$NANOCHAT_BASE_DIR" --candidate "$candidate" --kind=sft

python -u -m scripts.chat_rl --source=sft --model-tag="$sft_tag" --model-step=50 \
    --output-tag="$math_tag" --math-tokens=30000000 --code-tokens=0 --run=dummy
python -u -m scripts.evaluate --model "rl:$math_tag" --output "results/$math_tag.json"
python -m scripts.exp83_refinement stage --base-dir "$NANOCHAT_BASE_DIR" --candidate "$candidate" --kind=math

math_step=$(python - "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$math_tag" <<'PY'
from pathlib import Path
import sys
folder = Path(sys.argv[1])
steps = sorted(int(p.stem.split('_')[-1]) for p in folder.glob('model_*.pt'))
assert steps, f'No math RL checkpoint: {folder}'
print(steps[-1])
PY
)
[[ $math_step =~ ^[0-9]+$ ]] || { echo "Invalid math checkpoint step" >&2; exit 1; }
python -u -m scripts.chat_rl --source=rl --model-tag="$math_tag" --model-step="$math_step" \
    --output-tag="$code_tag" --math-tokens=0 --code-tokens=5000000 --run=dummy
python -u -m scripts.evaluate --model "rl:$code_tag" --output "results/$code_tag.json"
python -m scripts.exp83_refinement stage --base-dir "$NANOCHAT_BASE_DIR" --candidate "$candidate" --kind=code
