#!/bin/bash
#SBATCH --job-name=RN-exp44
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=exp44-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"

source_tag=d12_exp20_code_heavy
source_checkpoint="$NANOCHAT_BASE_DIR/chatsft_checkpoints/$source_tag"
output_tag=d12_exp44_exp20_mixed_rl_30m
target_checkpoint="$NANOCHAT_BASE_DIR/chatrl_checkpoints/$output_tag"
result_file="results/$output_tag.json"
required_files=(
    "$source_checkpoint/model_000085.pt"
    "$source_checkpoint/meta_000085.json"
    "$NANOCHAT_BASE_DIR/data/rl/gsm8k/manifest.json"
    "$NANOCHAT_BASE_DIR/data/rl/gsm8k/train.jsonl"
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
python - "$source_checkpoint/meta_000085.json" 1.0569037913889178e18 "$source_tag" <<'PYMETA'
import json, math, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    meta = json.load(stream)
config = meta["model_config"]
ledger = meta["compute_ledger"]
assert meta["step"] == 85
assert (config["n_layer"], config["n_embd"], config["sequence_len"]) == (12, 768, 1024)
assert ledger["stages"][-1]["stage"] == "sft" and ledger["stages"][-1]["step"] == 85
assert ledger["stages"][-1]["model_tag"] == sys.argv[3]
assert math.isclose(ledger["train_flops"], float(sys.argv[2]), rel_tol=1e-9)
assert ledger["train_flops"] + 3.1340998872e16 < 3e18
print(f"Verified SFT step 85 and parent ledger: {ledger['train_flops']:.6e} FLOPs")
PYMETA
mkdir -p results

python -u -m scripts.chat_rl --source=sft --model-tag="$source_tag" --model-step=85 --output-tag="$output_tag" --math-tokens=20000000 --code-tokens=10000000 --run=dummy

python -u -m scripts.evaluate --model "rl:$output_tag" --output "$result_file"
