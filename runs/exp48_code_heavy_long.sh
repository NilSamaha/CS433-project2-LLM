#!/bin/bash
#SBATCH --job-name=RN-exp48-codeheavy-5040
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=10:00:00
#SBATCH --output=exp48-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"

base_tag=d12_exp48_code_heavy_long_base
sft_tag=d12_exp48_code_heavy_long_sft
rl_tag=d12_exp48_code_heavy_long_rl
sft_result="results/$sft_tag.json"
rl_result="results/$rl_tag.json"
mixture=configs/mixtures/exp20_code_heavy.json

required_files=(
    "$mixture"
    "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl"
    "$NANOCHAT_BASE_DIR/tokenizer/token_bytes.pt"
    "$NANOCHAT_BASE_DIR/data/finemath/manifest.json"
    "$NANOCHAT_BASE_DIR/data/codeparrot/manifest.json"
    "$NANOCHAT_BASE_DIR/data/sft/gsm8k/manifest.json"
    "$NANOCHAT_BASE_DIR/data/sft/gsm8k/train.jsonl"
    "$NANOCHAT_BASE_DIR/data/sft/mbpp/manifest.json"
    "$NANOCHAT_BASE_DIR/data/sft/mbpp/train.jsonl"
    "$NANOCHAT_BASE_DIR/data/sft/tinygsm/manifest.json"
    "$NANOCHAT_BASE_DIR/data/sft/tinygsm/train.jsonl"
    "$NANOCHAT_BASE_DIR/data/sft/smoltalk/manifest.json"
    "$NANOCHAT_BASE_DIR/data/sft/smoltalk/train.jsonl"
    "$NANOCHAT_BASE_DIR/data/rl/gsm8k/manifest.json"
    "$NANOCHAT_BASE_DIR/data/rl/gsm8k/train.jsonl"
)
for file in "${required_files[@]}"; do
    [[ -f "$file" ]] || { echo "Missing required file: $file" >&2; exit 1; }
done
for checkpoint in "$NANOCHAT_BASE_DIR/base_checkpoints/$base_tag" \
                  "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$sft_tag" \
                  "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$rl_tag"; do
    [[ ! -e "$checkpoint" ]] || { echo "Checkpoint target already exists: $checkpoint" >&2; exit 1; }
done
for result in "$sft_result" "$rl_result"; do
    [[ ! -e "$result" ]] || { echo "Result already exists: $result" >&2; exit 1; }
done
python - "$mixture" <<'PYMIX'
import json, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    mixture = json.load(stream)
assert mixture["sources"] == {"finemath": 0.3, "codeparrot": 0.7}
print("Verified original Exp20 30/70 pretraining mixture")
PYMIX

python -m scripts.plan_budget --depth=12 --aspect-ratio=64 --head-dim=128 \
    --max-seq-len=1024 --window-pattern=L --pretrain-tokens=2642411520 \
    --sft-steps=85 --sft-batch-size=512 --rl-math-tokens=30000000 --rl-code-tokens=0
mkdir -p results

python -u -m scripts.base_train \
    --depth=12 --aspect-ratio=64 --head-dim=128 --max-seq-len=1024 \
    --window-pattern=L --mixture="$mixture" --num-iterations=5040 \
    --batch-size=512 --device-batch-size=32 --model-tag="$base_tag" --run=dummy

python -u -m scripts.chat_sft \
    --source=base --model-tag="$base_tag" --model-step=5040 \
    --output-tag="$sft_tag" \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --batch-size=512 --device-batch-size=32 \
    --val-every=0 --save-every=25 --run=dummy

python -u -m scripts.evaluate --model "sft:$sft_tag:85" --output "$sft_result"
python - "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$sft_tag/meta_000085.json" "$sft_result" <<'PYSFT'
import json, math, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    meta = json.load(stream)
with open(sys.argv[2], encoding="utf-8") as stream:
    result = json.load(stream)
ledger = meta["compute_ledger"]
assert ledger["stages"][-1]["stage"] == "sft" and ledger["stages"][-1]["step"] == 85
assert math.isclose(ledger["train_flops"], result["budget"]["total_flops"], rel_tol=1e-9)
assert ledger["train_flops"] + 3.1340998872e16 < 3e18
print(f"Verified Exp48 SFT step 85 and parent ledger: {ledger['train_flops']:.6e} FLOPs")
PYSFT

python -u -m scripts.chat_rl --source=sft --model-tag="$sft_tag" \
    --model-step=85 --output-tag="$rl_tag" \
    --math-tokens=30000000 --code-tokens=0 --run=dummy
python -u -m scripts.evaluate --model "rl:$rl_tag" --output "$rl_result"
