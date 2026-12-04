#!/bin/bash
#SBATCH --job-name=RN-moe-specialized
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=exp-moe-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
export OMP_NUM_THREADS=1
source .venv/bin/activate
mkdir -p results

# Required gates before a full training run.
python -m scripts.check_flops --depth 4 --max-seq-len 256 --moe-experts 4
python -m scripts.plan_budget --depth 12 --aspect-ratio 64 --head-dim 128 \
    --max-seq-len 1024 --window-pattern L --moe-experts 4 \
    --pretrain-tokens 1321205760 --sft-steps 85 --sft-batch-size 512

python -m scripts.prepare_data --config configs/data/exp05_specialized.json
python -m scripts.tok_train

python -u -m scripts.base_train \
    --depth=12 --aspect-ratio=64 --head-dim=128 --max-seq-len=1024 \
    --window-pattern=L --moe-experts=4 \
    --mixture=configs/mixtures/exp05_specialized.json \
    --num-iterations=2520 --batch-size=512 --device-batch-size=16 \
    --model-tag=d12_moe4_specialized --run=dummy

python -u -m scripts.chat_sft \
    --model-tag=d12_moe4_specialized --output-tag=d12_moe4_specialized \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --batch-size=512 --device-batch-size=16 \
    --val-every=0 --save-every=25 --run=dummy

python -u -m scripts.evaluate --model sft:d12_moe4_specialized \
    --output results/d12_moe4_specialized.json
python -m scripts.make_submission --model sft:d12_moe4_specialized \
    --runner runs/exp_moe_specialized.sh --out submission_moe_specialized
