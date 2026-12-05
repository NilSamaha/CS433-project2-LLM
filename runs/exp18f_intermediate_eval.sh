#!/bin/bash

#SBATCH --job-name=RN-exp18f
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=exp18f-%j.log

set -e

cd "$SLURM_SUBMIT_DIR"

export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1

source .venv/bin/activate

mkdir -p results

checkpoint_dir="$NANOCHAT_BASE_DIR/chatsft_checkpoints/d12_exp05_specialized"

for step in 25 50 75; do
    padded_step=$(printf '%06d' "$step")
    model_file="$checkpoint_dir/model_${padded_step}.pt"
    meta_file="$checkpoint_dir/meta_${padded_step}.json"
    result_file="results/d12_exp18f_sft_step${step}.json"

    for file in "$model_file" "$meta_file"; do
        if [ ! -f "$file" ]; then
            echo "Missing Exp05 SFT checkpoint file: $file" >&2
            exit 1
        fi
    done

    echo "=== EXP18F: OFFICIAL EVALUATION OF SFT STEP $step ==="

    python -u -m scripts.evaluate \
        --model "sft:d12_exp05_specialized:${step}" \
        --output "$result_file"

    python - "$meta_file" "$result_file" "$step" <<'PY'
import json
import math
import sys

meta_path, result_path, selected_step = sys.argv[1], sys.argv[2], int(sys.argv[3])
with open(meta_path, encoding="utf-8") as f:
    meta = json.load(f)
with open(result_path, encoding="utf-8") as f:
    result = json.load(f)

ledger = meta["compute_ledger"]
stages = ledger["stages"]
assert meta["step"] == selected_step
assert result["model"] == f"sft:d12_exp05_specialized:{selected_step}"
assert result["suite"] == "data/val"
assert result["config"] == {
    "num_samples": 1, "temperature": 0.0, "top_k": 50,
    "max_new_tokens": 512, "math_aggregation": "first", "code_selection": "first",
}
assert any(stage["stage"] == "sft" and stage["step"] == selected_step for stage in stages)

by_stage = {
    name: sum(stage["flops"] for stage in stages if stage["stage"] == name)
    for name in ("base_train", "sft", "rl")
}
budget = result["budget"]
for reported, expected in (
    (budget["pretrain_flops"], by_stage["base_train"]),
    (budget["sft_flops"], by_stage["sft"]),
    (budget["rl_flops"], by_stage["rl"]),
    (budget["total_flops"], ledger["train_flops"]),
    (ledger["train_flops"], sum(by_stage.values())),
):
    assert math.isclose(reported, expected, rel_tol=1e-12, abs_tol=1.0)
print(f"Verified step {selected_step} cumulative training FLOPs: {budget['total_flops']:.6e}")
PY
done

echo "=== EXP18F COMPLETE ==="
