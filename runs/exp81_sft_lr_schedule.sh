#!/bin/bash
#SBATCH --job-name=RN-exp81-sft-lr
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=exp81-%j.log
set -euo pipefail

if [[ -n ${SLURM_JOB_ID:-} || -n ${SLURM_SUBMIT_DIR:-} ]]; then
    repo_dir=${SLURM_SUBMIT_DIR:?Submit Exp81 from the repository root}
else
    repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
fi
[[ -f "$repo_dir/README.md" && -f "$repo_dir/scripts/exp81_control.py" ]] || {
    echo "Invalid repository or missing Exp81 checker: $repo_dir" >&2; exit 1;
}
if [[ "${EXP81_PATH_CHECK_ONLY:-0}" == 1 ]]; then
    echo "Resolved Exp81 repository: $repo_dir"
    exit 0
fi
cd "$repo_dir"
if [[ "${EXP81_STARTUP_CHECK_ONLY:-0}" == 1 ]]; then
    export NANOCHAT_BASE_DIR="${EXP81_TEST_BASE_DIR:?Set an isolated fixture base directory}"
else
    export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
fi
export OMP_NUM_THREADS=1
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"

base_tag=d12_exp48_code_heavy_long_base
control_sft=d12_exp81_control_sft50
treatment_sft=d12_exp81_schedule85_stop50_sft
control_rl=d12_exp81_control_math_rl_30m
treatment_rl=d12_exp81_schedule85_stop50_math_rl_30m
required=(
    scripts/exp81_control.py
    results/exp34_sft_token_census.json
    results/d12_exp48_code_heavy_long_sft.json
    results/d12_exp69_sft50_sft.json
    results/d12_exp69_sft50_math_rl_30m.json
    data/val/math_val.jsonl data/val/code_val.jsonl
    "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl"
    "$NANOCHAT_BASE_DIR/tokenizer/token_bytes.pt"
    "$NANOCHAT_BASE_DIR/base_checkpoints/$base_tag/model_005040.pt"
    "$NANOCHAT_BASE_DIR/base_checkpoints/$base_tag/meta_005040.json"
    "$NANOCHAT_BASE_DIR/base_checkpoints/$base_tag/optim_005040_rank0.pt"
    "$NANOCHAT_BASE_DIR/chatsft_checkpoints/d12_exp48_code_heavy_long_sft/meta_000085.json"
)
for source in finemath codeparrot; do
    required+=("$NANOCHAT_BASE_DIR/data/$source/manifest.json")
done
for source in gsm8k mbpp tinygsm smoltalk; do
    required+=("$NANOCHAT_BASE_DIR/data/sft/$source/manifest.json"
               "$NANOCHAT_BASE_DIR/data/sft/$source/train.jsonl")
done
required+=("$NANOCHAT_BASE_DIR/data/rl/gsm8k/manifest.json"
           "$NANOCHAT_BASE_DIR/data/rl/gsm8k/train.jsonl")
for file in "${required[@]}"; do
    [[ -s "$file" ]] || { echo "Missing required file: $file" >&2; exit 1; }
done
for tag in "$control_sft" "$treatment_sft"; do
    [[ ! -e "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tag" ]] || {
        echo "Checkpoint already exists: $tag" >&2; exit 1;
    }
done
for tag in "$control_rl" "$treatment_rl"; do
    [[ ! -e "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$tag" ]] || {
        echo "Checkpoint already exists: $tag" >&2; exit 1;
    }
done
for tag in "$control_sft" "$treatment_sft" "$control_rl" "$treatment_rl"; do
    [[ ! -e "results/$tag.json" ]] || { echo "Result already exists: $tag" >&2; exit 1; }
done
if [[ "${EXP81_STARTUP_CHECK_ONLY:-0}" == 1 ]]; then
    echo "Exp81 required-file and overwrite guards passed"
    exit 0
fi

python -m scripts.exp81_control budget
run_id="${SLURM_JOB_ID:-local-$(date +%Y%m%d%H%M%S)}"
audit_dir="$NANOCHAT_BASE_DIR/diagnostics/exp81/$run_id"
mkdir -p "$(dirname "$audit_dir")"
mkdir "$audit_dir" # refuse to reuse or overwrite prior audit output

python -m scripts.exp81_control parent --base-dir "$NANOCHAT_BASE_DIR" \
    --output "$audit_dir/control_parent.json"
python -u -m scripts.chat_sft \
    --source=base --model-tag="$base_tag" --model-step=5040 --load-optimizer=1 --require-optimizer-state=1 \
    --output-tag="$control_sft" --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --num-iterations=50 --stop-after-iterations=50 \
    --batch-size=512 --device-batch-size=32 --val-every=0 --save-every=50 \
    --prefix-audit-output="$audit_dir/control_sft_prefix.json" --run=dummy
python -m scripts.evaluate --model "sft:$control_sft:50" --output "results/$control_sft.json"
python -m scripts.exp81_control stage --base-dir "$NANOCHAT_BASE_DIR" --condition=control --kind=sft

python -m scripts.exp81_control parent --base-dir "$NANOCHAT_BASE_DIR" \
    --output "$audit_dir/treatment_parent.json"
cmp -s "$audit_dir/control_parent.json" "$audit_dir/treatment_parent.json" || {
    echo "Exp48 parent weights, optimizer, tokenizer or prepared data changed before treatment" >&2
    exit 1
}
python -u -m scripts.chat_sft \
    --source=base --model-tag="$base_tag" --model-step=5040 --load-optimizer=1 --require-optimizer-state=1 \
    --output-tag="$treatment_sft" --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --num-iterations=85 --stop-after-iterations=50 \
    --batch-size=512 --device-batch-size=32 --val-every=0 --save-every=50 \
    --prefix-audit-output="$audit_dir/treatment_sft_prefix.json" --run=dummy
python -m scripts.evaluate --model "sft:$treatment_sft:50" --output "results/$treatment_sft.json"
python -m scripts.exp81_control stage --base-dir "$NANOCHAT_BASE_DIR" --condition=treatment --kind=sft

# Do not begin RL unless the 50 consumed packed x/y prefixes and all controls match.
python -m scripts.exp81_control compare --base-dir "$NANOCHAT_BASE_DIR" \
    --control-parent "$audit_dir/control_parent.json" \
    --treatment-parent "$audit_dir/treatment_parent.json" \
    --control "$audit_dir/control_sft_prefix.json" \
    --treatment "$audit_dir/treatment_sft_prefix.json" \
    --output "$audit_dir/matched_prefix_and_lr.json"

for condition in control treatment; do
    if [[ "$condition" == control ]]; then
        sft_tag=$control_sft; rl_tag=$control_rl
    else
        sft_tag=$treatment_sft; rl_tag=$treatment_rl
    fi
    python -u -m scripts.chat_rl --source=sft --model-tag="$sft_tag" \
        --model-step=50 --output-tag="$rl_tag" \
        --math-tokens=30000000 --code-tokens=0 --run=dummy
    python -m scripts.evaluate --model "rl:$rl_tag" --output "results/$rl_tag.json"
    python -m scripts.exp81_control stage --base-dir "$NANOCHAT_BASE_DIR" \
        --condition="$condition" --kind=rl
done
python -m scripts.exp81_control compare-rl --base-dir "$NANOCHAT_BASE_DIR" \
    --output "$audit_dir/realized_sft_rl.json"
echo "Exp81 paired audit: $audit_dir"
