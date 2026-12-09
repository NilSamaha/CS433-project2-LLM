#!/bin/bash
# Independent Exp69 recipe replication: seed 123 changes pretraining initialization.
# SFT's fixed data shuffle and the professor's fixed RL streams/seeds are unchanged.
#SBATCH --job-name=RN-exp82-seed123
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=09:00:00
#SBATCH --output=exp82-%j.log
set -euo pipefail
continue_from_base=0
case "${1:-}" in
    "") ;;
    --continue-from-base) continue_from_base=1 ;;
    *) echo "Unsupported Exp82 option: $1" >&2; exit 2 ;;
esac

if [[ -n ${SLURM_JOB_ID:-} || -n ${SLURM_SUBMIT_DIR:-} ]]; then
    repo_dir=${SLURM_SUBMIT_DIR:?Submit Exp82 from the repository root}
else
    repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
fi
[[ -f "$repo_dir/README.md" && -f "$repo_dir/scripts/exp82_replication.py" ]] || {
    echo "Invalid repository or missing Exp82 guard: $repo_dir" >&2; exit 1;
}
if [[ ${EXP82_PATH_CHECK_ONLY:-0} == 1 ]]; then
    echo "Resolved Exp82 repository: $repo_dir"
    exit 0
fi
cd "$repo_dir"
if [[ ${EXP82_STARTUP_CHECK_ONLY:-0} == 1 ]]; then
    export NANOCHAT_BASE_DIR="${EXP82_TEST_BASE_DIR:?Set an isolated fixture base directory}"
else
    export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
fi
export OMP_NUM_THREADS=1
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"

base_tag=d12_exp82_seed123_base
sft_tag=d12_exp82_seed123_sft50
math_tag=d12_exp82_seed123_math_rl_30m
code_tag=d12_exp82_seed123_code_rl_5m
mixture=configs/mixtures/exp20_code_heavy.json
required=(
    "$mixture" scripts/exp82_replication.py results/exp34_sft_token_census.json
    results/d12_exp48_code_heavy_long_sft.json
    results/d12_exp48_code_heavy_long_rl.json
    results/d12_exp69_sft50_sft.json
    results/d12_exp69_sft50_math_rl_30m.json
    results/d12_exp69_sft50_code_rl_5m.json
    data/val/math_val.jsonl data/val/code_val.jsonl
    "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl"
    "$NANOCHAT_BASE_DIR/tokenizer/token_bytes.pt"
    "$NANOCHAT_BASE_DIR/base_checkpoints/d12_exp48_code_heavy_long_base/model_005040.pt"
    "$NANOCHAT_BASE_DIR/base_checkpoints/d12_exp48_code_heavy_long_base/meta_005040.json"
    "$NANOCHAT_BASE_DIR/base_checkpoints/d12_exp48_code_heavy_long_base/optim_005040_rank0.pt"
    "$NANOCHAT_BASE_DIR/chatsft_checkpoints/d12_exp48_code_heavy_long_sft/model_000085.pt"
    "$NANOCHAT_BASE_DIR/chatsft_checkpoints/d12_exp48_code_heavy_long_sft/meta_000085.json"
    "$NANOCHAT_BASE_DIR/chatsft_checkpoints/d12_exp69_sft50_sft/model_000050.pt"
    "$NANOCHAT_BASE_DIR/chatsft_checkpoints/d12_exp69_sft50_sft/meta_000050.json"
    "$NANOCHAT_BASE_DIR/chatrl_checkpoints/d12_exp69_sft50_math_rl_30m/model_000757.pt"
    "$NANOCHAT_BASE_DIR/chatrl_checkpoints/d12_exp69_sft50_math_rl_30m/meta_000757.json"
    "$NANOCHAT_BASE_DIR/chatrl_checkpoints/d12_exp69_sft50_code_rl_5m/model_000105.pt"
    "$NANOCHAT_BASE_DIR/chatrl_checkpoints/d12_exp69_sft50_code_rl_5m/meta_000105.json"
)
for source in finemath codeparrot; do
    required+=("$NANOCHAT_BASE_DIR/data/$source/manifest.json")
done
for source in gsm8k mbpp tinygsm smoltalk; do
    required+=("$NANOCHAT_BASE_DIR/data/sft/$source/manifest.json"
               "$NANOCHAT_BASE_DIR/data/sft/$source/train.jsonl")
done
for source in gsm8k tinygsm mbpp; do
    required+=("$NANOCHAT_BASE_DIR/data/rl/$source/manifest.json"
               "$NANOCHAT_BASE_DIR/data/rl/$source/train.jsonl")
done
if (( continue_from_base )); then
    required+=("results/$base_tag.json")
    for name in model_005040.pt meta_005040.json optim_005040_rank0.pt; do
        required+=("$NANOCHAT_BASE_DIR/base_checkpoints/$base_tag/$name")
    done
fi
for file in "${required[@]}"; do
    [[ -s "$file" ]] || { echo "Missing required file: $file" >&2; exit 1; }
done
output_tags=("$sft_tag" "$math_tag" "$code_tag")
if (( ! continue_from_base )); then output_tags+=("$base_tag"); fi
for tag in "${output_tags[@]}"; do
    [[ ! -e "results/$tag.json" ]] || { echo "Result already exists: $tag" >&2; exit 1; }
done
[[ ! -e "results/$sft_tag.prefix_audit.json" ]] || {
    echo "SFT audit already exists: $sft_tag" >&2; exit 1;
}
for tag in "$math_tag" "$code_tag"; do
    [[ ! -e "results/$tag.gpu_memory_mib.txt" ]] || {
        echo "GPU-memory trace already exists: $tag" >&2; exit 1;
    }
done
targets=("$NANOCHAT_BASE_DIR/chatsft_checkpoints/$sft_tag"
         "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$math_tag"
         "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$code_tag")
if (( ! continue_from_base )); then targets+=("$NANOCHAT_BASE_DIR/base_checkpoints/$base_tag"); fi
for target in "${targets[@]}"; do
    [[ ! -e "$target" ]] || { echo "Checkpoint target already exists: $target" >&2; exit 1; }
done
if [[ ${EXP82_STARTUP_CHECK_ONLY:-0} == 1 ]]; then
    echo "Exp82 required-file and overwrite guards passed"
    exit 0
fi

python -m scripts.exp82_replication preflight
python -m scripts.exp82_replication reference --base-dir "$NANOCHAT_BASE_DIR"
echo "Seed policy: Exp48 model initialization=42 (inferred from its code); Exp82=123."
echo "SFT TaskMixture=42; SFT compute_init=42; RL problem streams=1234, rollouts=fixed per problem/step."
mkdir -p results

# Pretraining and SFT report torch.cuda peak allocation directly. The protected
# RL trainer does not; sample the allocated GPU externally during each RL stage.
monitor_pid=
monitor_trace=
stop_gpu_monitor() {
    if [[ -n ${monitor_pid:-} ]]; then
        kill "$monitor_pid" 2>/dev/null || true
        wait "$monitor_pid" 2>/dev/null || true
        awk 'NF && $1 + 0 > peak { peak = $1 + 0 } END { if (peak) printf "RL sampled GPU memory peak: %.0f MiB (%s)\n", peak, FILENAME; else print "RL GPU memory sample unavailable" }' "$monitor_trace"
        monitor_pid=
    fi
}
trap stop_gpu_monitor EXIT
start_gpu_monitor() {
    monitor_trace="results/$1.gpu_memory_mib.txt"
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "nvidia-smi unavailable; RL peak GPU memory cannot be sampled" >&2
        return
    fi
    (
        while true; do
            nvidia-smi -i "${SLURM_JOB_GPUS:-0}" --query-gpu=memory.used \
                --format=csv,noheader,nounits 2>/dev/null || exit 0
            sleep 2
        done
    ) > "$monitor_trace" &
    monitor_pid=$!
}

if (( continue_from_base )); then
    audit_dir="$NANOCHAT_BASE_DIR/diagnostics/exp82-continuation/${SLURM_JOB_ID:-local-$(date +%Y%m%d%H%M%S)}"
    python -m scripts.exp82_replication continuation --base-dir "$NANOCHAT_BASE_DIR" \
        --audit-output="$audit_dir/parent.json"
else
    python -u -m scripts.base_train \
    --depth=12 --aspect-ratio=64 --head-dim=128 --max-seq-len=1024 \
    --window-pattern=L --mixture="$mixture" --num-iterations=5040 \
    --batch-size=512 --device-batch-size=32 --init-seed=123 \
    --log-packed-source-tokens --model-tag="$base_tag" --run=dummy
    python -u -m scripts.evaluate --model "base:$base_tag:5040" --output "results/$base_tag.json"
fi
select_step() {
    local step
    step=$(python -m scripts.exp82_replication stage --base-dir "$NANOCHAT_BASE_DIR" --kind="$1") || return
    [[ "$step" =~ ^[0-9]+$ ]] || { echo "Invalid checkpoint selector output: $step" >&2; return 2; }
    printf '%s\n' "$step"
}
base_step=$(select_step base)

python -u -m scripts.chat_sft \
    --source=base --model-tag="$base_tag" --model-step="$base_step" --load-optimizer=1 --require-optimizer-state=1 \
    --output-tag="$sft_tag" --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --num-iterations=50 --batch-size=512 --device-batch-size=32 \
    --val-every=0 --save-every=25 \
    --prefix-audit-output="results/$sft_tag.prefix_audit.json" --run=dummy
python -u -m scripts.evaluate --model "sft:$sft_tag:50" --output "results/$sft_tag.json"
sft_step=$(select_step sft)

start_gpu_monitor "$math_tag"
python -u -m scripts.chat_rl --source=sft --model-tag="$sft_tag" \
    --model-step="$sft_step" --output-tag="$math_tag" \
    --math-tokens=30000000 --code-tokens=0 --run=dummy
stop_gpu_monitor
python -u -m scripts.evaluate --model "rl:$math_tag" --output "results/$math_tag.json"
math_step=$(select_step math)

start_gpu_monitor "$code_tag"
python -u -m scripts.chat_rl --source=rl --model-tag="$math_tag" \
    --model-step="$math_step" --output-tag="$code_tag" \
    --math-tokens=0 --code-tokens=5000000 --run=dummy
stop_gpu_monitor
python -u -m scripts.evaluate --model "rl:$code_tag" --output "results/$code_tag.json"
python -m scripts.exp82_replication stage --base-dir "$NANOCHAT_BASE_DIR" --kind=code
echo "Exp82 replication ends after code RL; compare every stage with Exp69, regardless of score."
