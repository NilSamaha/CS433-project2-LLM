#!/bin/bash
# Shared startup and training path for the three independently trained Exp34 jobs.
# The caller sets candidate, sft_tag and rl_tag, and owns its Slurm directives.
set -euo pipefail
[[ -n ${repo_dir:-} && -f "$repo_dir/README.md" && -f "$repo_dir/runs/exp34_sft_rl_common.sh" ]] || {
    echo "Invalid repository path for Exp34: ${repo_dir:-unset}" >&2
    exit 1
}
cd "$repo_dir"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"

plan_file=results/exp34_sft_feasibility.json
census_file=results/exp34_sft_token_census.json
base_tag=d12_exp20_code_heavy
base_checkpoint="$NANOCHAT_BASE_DIR/base_checkpoints/$base_tag"
sft_checkpoint="$NANOCHAT_BASE_DIR/chatsft_checkpoints/$sft_tag"
rl_checkpoint="$NANOCHAT_BASE_DIR/chatrl_checkpoints/$rl_tag"
sft_result="results/$sft_tag.json"
rl_result="results/$rl_tag.json"

required_files=(
    "$plan_file" "$census_file" "results/$base_tag.json"
    "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl"
    "$NANOCHAT_BASE_DIR/tokenizer/token_bytes.pt"
    "$base_checkpoint/model_002520.pt"
    "$base_checkpoint/meta_002520.json"
    "$NANOCHAT_BASE_DIR/data/rl/gsm8k/manifest.json"
    "$NANOCHAT_BASE_DIR/data/rl/gsm8k/train.jsonl"
)
for source in gsm8k mbpp tinygsm smoltalk; do
    required_files+=("$NANOCHAT_BASE_DIR/data/sft/$source/manifest.json")
    required_files+=("$NANOCHAT_BASE_DIR/data/sft/$source/train.jsonl")
done
for file in "${required_files[@]}"; do
    [[ -s "$file" ]] || { echo "Missing required file: $file" >&2; exit 1; }
done
for target in "$sft_checkpoint" "$rl_checkpoint" "$sft_result" "$rl_result"; do
    [[ ! -e "$target" ]] || { echo "Output already exists: $target" >&2; exit 1; }
done

python - "$candidate" "$plan_file" "$census_file" "$base_checkpoint/meta_002520.json" \
    "results/$base_tag.json" "$NANOCHAT_BASE_DIR" <<'PYVERIFY'
import hashlib, json, math, sys
from pathlib import Path
from nanochat.sft_token_sampler import SOURCES, rows_sha256
from scripts.plan_budget import build_model, stage_cost

candidate, plan_path, census_path, meta_path, result_path, base_dir = sys.argv[1:]
plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
census = json.loads(Path(census_path).read_text(encoding="utf-8"))
meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
result = json.loads(Path(result_path).read_text(encoding="utf-8"))
def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
assert plan["status"] == "feasible"
assert plan["census_sha256"] == digest(census_path)
assert plan["tokenizer_sha256"] == census["tokenizer_sha256"] == digest(
    Path(base_dir) / "tokenizer" / "tokenizer.pkl")
assert plan["manifests"] == census["manifests"]
for source in SOURCES:
    root = Path(base_dir) / "data" / "sft" / source
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["fingerprint"] == plan["manifests"][source]["fingerprint"]
    assert manifest["counts"]["train"] == plan["manifests"][source]["train_rows"]
    assert digest(root / "train.jsonl") == plan["train_jsonl_sha256"][source]
assert plan["matched_training_target_slots"] == 44_564_480
assert set(plan["candidates"]) == {"Exp34A", "Exp34B", "Exp34Control"}
for name, inventory in plan["candidates"].items():
    assert inventory["status"] == "feasible"
    assert (inventory["steps"], inventory["batch_size"], inventory["device_batch_size"],
            inventory["max_seq_len"], len(inventory["rows"]), inventory["training_target_slots"]) == (
            85, 512, 32, 1024, 43_520, 44_564_480)
    assert inventory["rows_sha256"] == rows_sha256(inventory["rows"])
    assert inventory["empty_rows"] == inventory["zero_loss_rows"] == 0
    assert inventory["exposure"]["mbpp"]["max_exposure"] <= 16
selected = plan["candidates"][candidate]
assert meta["step"] == 2520
config, ledger = meta["model_config"], meta["compute_ledger"]
assert (config["n_layer"], config["n_embd"], config["sequence_len"]) == (12, 768, 1024)
assert ledger["stages"][-1]["stage"] == "base_train"
assert ledger["stages"][-1]["step"] == 2520
assert ledger["stages"][-1]["model_tag"] == "d12_exp20_code_heavy"
assert result["model"] == "sft:d12_exp20_code_heavy"
assert result["suite"] == "data/val" and result["summary"]["num_problems"] == 638
assert math.isclose(ledger["train_flops"], result["budget"]["pretrain_flops"], rel_tol=1e-9)
model = build_model({})
sft_flops = stage_cost({"stage": "sft", "steps": 85, "batch_size": 512}, model)[1]
rl_flops = stage_cost({"stage": "rl", "math_tokens": 30_000_000, "code_tokens": 0}, model)[1]
assert ledger["train_flops"] + sft_flops + rl_flops < 3e18
print(f"Verified {candidate}: inventory {selected['rows_sha256']}, "
      f"{selected['supervised_target_tokens']:,} supervised tokens, "
      f"MBPP maximum exposure {selected['exposure']['mbpp']['max_exposure']}; "
      f"projected cumulative {ledger['train_flops'] + sft_flops + rl_flops:.6e} FLOPs")
PYVERIFY

python -u -m scripts.chat_sft \
    --source=base --model-tag="$base_tag" --model-step=2520 \
    --output-tag="$sft_tag" --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --num-iterations=85 --batch-size=512 --device-batch-size=32 \
    --token-balanced-plan="$plan_file" --token-balanced-candidate="$candidate" \
    --val-every=0 --save-every=25 --run=dummy

python -u -m scripts.evaluate --model "sft:$sft_tag:85" --output "$sft_result"
python - "$sft_checkpoint/meta_000085.json" "$sft_result" "$candidate" \
    "$sft_tag" "$plan_file" <<'PYSFT'
import json, math, sys
from pathlib import Path
from scripts.plan_budget import build_model, stage_cost
meta = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
result = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
candidate, tag, plan_path = sys.argv[3:]
plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))["candidates"][candidate]
ledger = meta["compute_ledger"]
assert meta["step"] == 85 and result["model"] == f"sft:{tag}:85"
assert result["suite"] == "data/val" and result["summary"]["num_problems"] == 638
assert result["config"]["num_samples"] == 1 and result["config"]["temperature"] == 0.0
assert ledger["stages"][-1]["stage"] == "sft"
assert ledger["stages"][-1]["model_tag"] == tag and ledger["stages"][-1]["step"] == 85
assert ledger["stages"][-1]["parent"] == "base:d12_exp20_code_heavy:2520"
assert ledger["stages"][-1]["token_balanced"]["rows_sha256"] == plan["rows_sha256"]
assert math.isclose(ledger["train_flops"], result["budget"]["total_flops"], rel_tol=1e-9)
rl_flops = stage_cost({"stage": "rl", "math_tokens": 30_000_000, "code_tokens": 0}, build_model({}))[1]
assert ledger["train_flops"] + rl_flops < 3e18
print(f"Verified {candidate} SFT ledger: {ledger['train_flops']:.6e} cumulative FLOPs")
PYSFT

python -u -m scripts.chat_rl --source=sft --model-tag="$sft_tag" --model-step=85 \
    --output-tag="$rl_tag" --math-tokens=30000000 --code-tokens=0 --run=dummy
python -u -m scripts.evaluate --model "rl:$rl_tag" --output "$rl_result"
python - "$rl_checkpoint" "$rl_result" "$rl_tag" "$sft_tag" <<'PYRL'
import json, math, sys
from pathlib import Path
checkpoint, result_path = map(Path, sys.argv[1:3])
tag, parent_tag = sys.argv[3:]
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
assert last["parent"] == f"sft:{parent_tag}:85"
assert math.isclose(ledger["train_flops"], result["budget"]["total_flops"], rel_tol=1e-9)
assert ledger["train_flops"] < 3e18
print(f"Verified {tag} final ledger: {ledger['train_flops']:.6e} cumulative FLOPs")
PYRL
