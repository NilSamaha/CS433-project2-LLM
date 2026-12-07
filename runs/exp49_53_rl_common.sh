#!/bin/bash
# Shared continuation path for Exp49–59; each caller sets source_kind,
# source_tag, output_tag, math_tokens and code_tokens.
set -euo pipefail
[[ -n ${repo_dir:-} && -f "$repo_dir/README.md" && -f "$repo_dir/runs/exp49_53_rl_common.sh" ]] || {
    echo "Invalid repository path for sequential RL: ${repo_dir:-unset}" >&2
    exit 1
}
cd "$repo_dir"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"

case "$source_kind" in
    rl) source_checkpoint="$NANOCHAT_BASE_DIR/chatrl_checkpoints/$source_tag" ;;
    sft) source_checkpoint="$NANOCHAT_BASE_DIR/chatsft_checkpoints/$source_tag" ;;
    *) echo "Unsupported source kind: $source_kind" >&2; exit 1 ;;
esac
parent_result="results/$source_tag.json"
target_checkpoint="$NANOCHAT_BASE_DIR/chatrl_checkpoints/$output_tag"
result_file="results/$output_tag.json"
[[ -d "$source_checkpoint" ]] || { echo "Missing parent checkpoint directory: $source_checkpoint" >&2; exit 1; }
required_files=("$parent_result")
if [[ "$source_tag" == d12_exp52_exp46_math_rl_5m ]]; then
    required_files+=("results/d12_exp46_exp40_code_rl_5m.json")
elif [[ "$source_tag" == d12_exp58_exp48_code_rl_5m ]]; then
    required_files+=("results/d12_exp48_code_heavy_long_rl.json")
fi
if (( math_tokens > 0 )); then
    required_files+=("$NANOCHAT_BASE_DIR/data/rl/gsm8k/manifest.json")
    required_files+=("$NANOCHAT_BASE_DIR/data/rl/gsm8k/train.jsonl")
fi
if (( code_tokens > 0 )); then
    for source in tinygsm mbpp; do
        required_files+=("$NANOCHAT_BASE_DIR/data/rl/$source/manifest.json")
        required_files+=("$NANOCHAT_BASE_DIR/data/rl/$source/train.jsonl")
    done
fi
for file in "${required_files[@]}"; do
    [[ -s "$file" ]] || { echo "Missing required file: $file" >&2; exit 1; }
done
for target in "$target_checkpoint" "$result_file"; do
    [[ ! -e "$target" ]] || { echo "Output already exists: $target" >&2; exit 1; }
done

# Select the final saved model only when its cumulative metadata ledger agrees
# with the committed official evaluation. The fixed RL stage starts a new optimizer.
parent_step=$(python - "$source_checkpoint" "$parent_result" "$source_kind" \
    "$source_tag" "$math_tokens" "$code_tokens" <<'PYVERIFY'
import json, math, sys
from pathlib import Path
from scripts.plan_budget import build_model, stage_cost

checkpoint, result_path = Path(sys.argv[1]), Path(sys.argv[2])
kind, tag = sys.argv[3:5]
math_tokens, code_tokens = map(int, sys.argv[5:7])
steps = [int(path.stem.split("_")[-1]) for path in checkpoint.glob("model_*.pt")]
assert steps, f"No model checkpoints in {checkpoint}"
step = max(steps)
if kind == "sft":
    assert step == 85, f"Expected original Exp20 SFT step 85, found {step}"
meta_path = checkpoint / f"meta_{step:06d}.json"
assert meta_path.is_file(), f"Missing parent metadata: {meta_path}"
meta = json.loads(meta_path.read_text(encoding="utf-8"))
result = json.loads(result_path.read_text(encoding="utf-8"))
config, ledger, budget = meta["model_config"], meta["compute_ledger"], result["budget"]
assert meta.get("step", step) == step
assert result["model"] == f"{kind}:{tag}"
assert result["suite"] == "data/val" and result["summary"]["num_problems"] == 638
assert result["config"]["num_samples"] == 1 and result["config"]["temperature"] == 0.0
assert (config["n_layer"], config["n_embd"], config["sequence_len"]) == (12, 768, 1024)
assert any(stage["stage"] == "base_train" for stage in ledger["stages"])
assert any(stage["stage"] == "sft" for stage in ledger["stages"])
last = ledger["stages"][-1]
assert last["stage"] == kind and last["model_tag"] == tag and last["step"] == step
rl_stages = [stage for stage in ledger["stages"] if stage["stage"] == "rl"]
if kind == "sft":
    assert tag == "d12_exp20_code_heavy" and step == 85 and not rl_stages
elif tag == "d12_exp40_exp20_math_rl_30m":
    assert step == 714 and len(rl_stages) == 1
    assert last["parent"] == "sft:d12_exp20_code_heavy:85"
elif tag == "d12_exp46_exp40_code_rl_5m":
    assert len(rl_stages) == 2
    assert rl_stages[0]["model_tag"] == "d12_exp40_exp20_math_rl_30m"
    assert rl_stages[0]["step"] == 714
    assert last["parent"] == "rl:d12_exp40_exp20_math_rl_30m:714"
elif tag == "d12_exp52_exp46_math_rl_5m":
    assert len(rl_stages) == 3
    assert [stage["model_tag"] for stage in rl_stages] == [
        "d12_exp40_exp20_math_rl_30m",
        "d12_exp46_exp40_code_rl_5m",
        tag,
    ]
    assert rl_stages[0]["step"] == 714
    assert rl_stages[1]["parent"] == "rl:d12_exp40_exp20_math_rl_30m:714"
    assert last["parent"] == f"rl:d12_exp46_exp40_code_rl_5m:{rl_stages[1]['step']}"
    ancestor = json.loads(Path("results/d12_exp46_exp40_code_rl_5m.json").read_text(encoding="utf-8"))
    assert math.isclose(sum(stage["flops"] for stage in ledger["stages"][:-1]),
                        ancestor["budget"]["total_flops"], rel_tol=1e-9)
elif tag == "d12_exp48_code_heavy_long_rl":
    assert len(rl_stages) == 1
    assert ledger["stages"][0]["model_tag"] == "d12_exp48_code_heavy_long_base"
    assert ledger["stages"][0]["step"] == 5040
    assert ledger["stages"][1]["model_tag"] == "d12_exp48_code_heavy_long_sft"
    assert ledger["stages"][1]["step"] == 85
    assert last["parent"] == "sft:d12_exp48_code_heavy_long_sft:85"
elif tag == "d12_exp58_exp48_code_rl_5m":
    assert len(rl_stages) == 2
    assert rl_stages[0]["model_tag"] == "d12_exp48_code_heavy_long_rl"
    assert rl_stages[0]["parent"] == "sft:d12_exp48_code_heavy_long_sft:85"
    assert last["parent"] == f"rl:d12_exp48_code_heavy_long_rl:{rl_stages[0]['step']}"
    ancestor = json.loads(Path("results/d12_exp48_code_heavy_long_rl.json").read_text(encoding="utf-8"))
    assert math.isclose(sum(stage["flops"] for stage in ledger["stages"][:-1]),
                        ancestor["budget"]["total_flops"], rel_tol=1e-9)
assert math.isclose(ledger["train_flops"], budget["total_flops"], rel_tol=1e-9)
assert math.isclose(sum(stage["flops"] for stage in ledger["stages"] if stage["stage"] == "rl"),
                    budget["rl_flops"], rel_tol=1e-9)
model = build_model({})
increment = stage_cost({"stage": "rl", "math_tokens": math_tokens,
                        "code_tokens": code_tokens}, model)[1]
assert ledger["train_flops"] + increment < 3e18
assert ledger["train_flops"] + 1.2 * increment < 3e18, "Insufficient RL overshoot headroom"
print(step)
PYVERIFY
)
echo "Verified final $source_kind:$source_tag:$parent_step and inherited ledger"

python -u -m scripts.chat_rl --source="$source_kind" --model-tag="$source_tag" \
    --model-step="$parent_step" --output-tag="$output_tag" \
    --math-tokens="$math_tokens" --code-tokens="$code_tokens" --run=dummy
python -u -m scripts.evaluate --model "rl:$output_tag" --output "$result_file"
python - "$target_checkpoint" "$result_file" "$output_tag" "$source_kind" \
    "$source_tag" "$parent_step" <<'PYRL'
import json, math, sys
from pathlib import Path
checkpoint, result_path = map(Path, sys.argv[1:3])
tag, parent_kind, parent_tag, parent_step = sys.argv[3:]
steps = [int(path.stem.split("_")[-1]) for path in checkpoint.glob("model_*.pt")]
assert steps, f"No RL model checkpoint in {checkpoint}"
step = max(steps)
meta = json.loads((checkpoint / f"meta_{step:06d}.json").read_text(encoding="utf-8"))
result = json.loads(result_path.read_text(encoding="utf-8"))
ledger = meta["compute_ledger"]
last = ledger["stages"][-1]
assert result["model"] == f"rl:{tag}" and result["suite"] == "data/val"
assert result["summary"]["num_problems"] == 638
assert result["config"]["num_samples"] == 1 and result["config"]["temperature"] == 0.0
assert last["stage"] == "rl" and last["model_tag"] == tag and last["step"] == step
assert last["parent"] == f"{parent_kind}:{parent_tag}:{parent_step}"
assert math.isclose(ledger["train_flops"], result["budget"]["total_flops"], rel_tol=1e-9)
assert ledger["train_flops"] < 3e18
print(f"Verified {tag} final ledger: {ledger['train_flops']:.6e} cumulative FLOPs")
PYRL
