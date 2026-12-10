#!/bin/bash
#SBATCH --job-name=RN-exp89-exp48-tokenSFT-math-code
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=exp89-exp48-replication-%j.log
set -euo pipefail
if [[ -n ${SLURM_JOB_ID:-} || -n ${SLURM_SUBMIT_DIR:-} ]]; then
    repo_dir=${SLURM_SUBMIT_DIR:?Submit from the repository root}
else
    repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
fi
[[ -f "$repo_dir/scripts/exp89_replication.py" ]] || { echo "Missing Exp89 checker" >&2; exit 1; }
if [[ ${EXP89_PATH_CHECK_ONLY:-0} == 1 ]]; then echo "$repo_dir"; exit 0; fi
cd "$repo_dir"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"
mkdir -p results
if [[ ${EXP89_PREFLIGHT_ONLY:-0} == 1 ]]; then
    python -m scripts.exp89_replication preflight --base-dir "$NANOCHAT_BASE_DIR"
    exit 0
fi
python -m scripts.exp89_replication start --base-dir "$NANOCHAT_BASE_DIR"
sft_tag=d12_exp89_exp48_control_sft50
math_tag=d12_exp89_exp48_math_rl_30m
code_tag=d12_exp89_exp48_code_rl_7p5m
set -o noclobber
: > "results/$sft_tag.training.log"
python -u -m scripts.chat_sft --source=base --model-tag=d12_exp48_code_heavy_long_base --model-step=5040 \
    --load-optimizer=1 --require-optimizer-state=1 --output-tag="$sft_tag" \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --num-iterations=50 --batch-size=512 --device-batch-size=32 --val-every=0 --save-every=25 \
    --token-balanced-plan=results/exp83_sft_feasibility.json --token-balanced-candidate=Exp83Control \
    --replicate-exp83-control --prefix-audit-output=results/exp89.sft_prefix.json --run=dummy \
    2>&1 | tee -a "results/$sft_tag.training.log"
python -u -m scripts.evaluate --model "sft:$sft_tag:50" --output "results/$sft_tag.json"
sft_step=$(python -m scripts.exp89_replication stage --base-dir "$NANOCHAT_BASE_DIR" --kind=sft)
[[ $sft_step == 50 ]] || { echo "Invalid SFT checkpoint step: $sft_step" >&2; exit 1; }
: > "results/$math_tag.training.log"
python -u -m scripts.chat_rl --source=sft --model-tag="$sft_tag" --model-step="$sft_step" \
    --output-tag="$math_tag" --math-tokens=30000000 --code-tokens=0 --run=dummy \
    2>&1 | tee -a "results/$math_tag.training.log"
python -u -m scripts.evaluate --model "rl:$math_tag" --output "results/$math_tag.json"
math_step=$(python -m scripts.exp89_replication stage --base-dir "$NANOCHAT_BASE_DIR" --kind=math)
[[ $math_step =~ ^[0-9]+$ ]] || { echo "Invalid math checkpoint step: $math_step" >&2; exit 1; }
: > "results/$code_tag.training.log"
python -u -m scripts.chat_rl --source=rl --model-tag="$math_tag" --model-step="$math_step" \
    --output-tag="$code_tag" --math-tokens=0 --code-tokens=7500000 --run=dummy \
    2>&1 | tee -a "results/$code_tag.training.log"
python -u -m scripts.evaluate --model "rl:$code_tag" --output "results/$code_tag.json"
python -m scripts.exp89_replication stage --base-dir "$NANOCHAT_BASE_DIR" --kind=code
