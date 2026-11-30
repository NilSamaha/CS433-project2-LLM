#!/bin/bash

#SBATCH --job-name=RN-baseline
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=baseline-%j.log

set -e

cd "$HOME/projects/CS433-project2-LLM"

export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1

source .venv/bin/activate

mkdir -p results

echo "=== PRETRAINING ==="

python -u -m scripts.base_train \
    --depth=12 --max-seq-len=1024 --window-pattern=L \
    --mixture=configs/mixtures/baseline.json \
    --num-iterations=2520 \
    --device-batch-size=32 \
    --model-tag=d12_baseline --run=dummy

echo "=== SUPERVISED FINE-TUNING ==="

python -u -m scripts.chat_sft \
    --model-tag=d12_baseline --output-tag=d12_baseline \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --device-batch-size=32 \
    --val-every=0 --save-every=25 \
    --run=dummy

echo "=== EVALUATION ==="

python -u -m scripts.evaluate \
    --model sft:d12_baseline \
    --output results/d12_baseline.json

echo "=== PACKAGING ==="

python -m scripts.make_submission \
    --model sft:d12_baseline \
    --runner runs/baseline.sh \
    --out "$NANOCHAT_BASE_DIR/submission_baseline"

echo "=== BASELINE COMPLETE ==="
