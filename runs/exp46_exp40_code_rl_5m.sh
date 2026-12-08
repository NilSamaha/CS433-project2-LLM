#!/bin/bash
#SBATCH --job-name=RN-exp46-math30M-code5M
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=exp46-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"

source_tag=d12_exp40_exp20_math_rl_30m
source_checkpoint="$NANOCHAT_BASE_DIR/chatrl_checkpoints/$source_tag"
parent_result="results/$source_tag.json"
output_tag=d12_exp46_exp40_code_rl_5m
target_checkpoint="$NANOCHAT_BASE_DIR/chatrl_checkpoints/$output_tag"
result_file="results/$output_tag.json"

[[ -d "$source_checkpoint" ]] || { echo "Missing parent checkpoint directory: $source_checkpoint" >&2; exit 1; }
required_files=(
    "$parent_result"
    "$NANOCHAT_BASE_DIR/data/rl/tinygsm/manifest.json"
    "$NANOCHAT_BASE_DIR/data/rl/tinygsm/train.jsonl"
    "$NANOCHAT_BASE_DIR/data/rl/mbpp/manifest.json"
    "$NANOCHAT_BASE_DIR/data/rl/mbpp/train.jsonl"
)
for file in "${required_files[@]}"; do
    [[ -f "$file" ]] || { echo "Missing required file: $file" >&2; exit 1; }
done
[[ ! -e "$target_checkpoint" ]] || { echo "Checkpoint target already exists: $target_checkpoint" >&2; exit 1; }
[[ ! -e "$result_file" ]] || { echo "Result already exists: $result_file" >&2; exit 1; }

# Select the last saved RL model only if its cumulative ledger matches the
# committed official evaluation. chat_rl starts a new optimizer for this stage.
parent_step=$(python - "$source_checkpoint" "$parent_result" "$source_tag" <<'PYMETA'
import json, math, sys
from pathlib import Path

checkpoint, result_path, tag = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
steps = [int(path.stem.split("_")[-1]) for path in checkpoint.glob("model_*.pt")]
assert steps, f"No model checkpoints in {checkpoint}"
step = max(steps)
meta_path = checkpoint / f"meta_{step:06d}.json"
assert meta_path.is_file(), f"Missing parent metadata: {meta_path}"
meta = json.loads(meta_path.read_text(encoding="utf-8"))
result = json.loads(result_path.read_text(encoding="utf-8"))
config, ledger, budget = meta["model_config"], meta["compute_ledger"], result["budget"]
assert result["model"] == f"rl:{tag}"
assert result["suite"] == "data/val" and result["summary"]["num_problems"] == 638
assert result["config"]["num_samples"] == 1 and result["config"]["temperature"] == 0.0
assert (config["n_layer"], config["n_embd"], config["sequence_len"]) == (12, 768, 1024)
assert any(stage["stage"] == "base_train" for stage in ledger["stages"])
assert any(stage["stage"] == "sft" for stage in ledger["stages"])
assert ledger["stages"][-1]["stage"] == "rl"
assert ledger["stages"][-1]["model_tag"] == tag and ledger["stages"][-1]["step"] == step
assert math.isclose(ledger["train_flops"], budget["total_flops"], rel_tol=1e-9)
assert math.isclose(sum(stage["flops"] for stage in ledger["stages"] if stage["stage"] == "rl"),
                    budget["rl_flops"], rel_tol=1e-9)
assert ledger["train_flops"] + 5.223499812e15 < 3e18
print(step)
PYMETA
)
echo "Verified final Exp40 RL step $parent_step and inherited ledger"
mkdir -p results

python -u -m scripts.chat_rl --source=rl --model-tag="$source_tag" --model-step="$parent_step" --output-tag="$output_tag" --math-tokens=0 --code-tokens=5000000 --run=dummy
python -u -m scripts.evaluate --model "rl:$output_tag" --output "$result_file"
