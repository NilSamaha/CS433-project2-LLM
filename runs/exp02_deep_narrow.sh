#!/bin/bash

#SBATCH --job-name=RN-exp02
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=exp02-%j.log

set -e

cd "$HOME/projects/CS433-project2-LLM"

export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1

source .venv/bin/activate

mkdir -p results

echo "=== EXP02: DEEP AND NARROW ==="

echo "=== PRETRAINING ==="

python -u -m scripts.base_train \
    --depth=24 \
    --aspect-ratio=21 \
    --head-dim=128 \
    --max-seq-len=1024 \
    --window-pattern=L \
    --mixture=configs/mixtures/baseline.json \
    --num-iterations=5544 \
    --batch-size=512 \
    --device-batch-size=16 \
    --model-tag=d24_exp02_deep \
    --run=dummy

echo "=== SUPERVISED FINE-TUNING ==="

python -u -m scripts.chat_sft \
    --model-tag=d24_exp02_deep \
    --output-tag=d24_exp02_deep \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --batch-size=512 \
    --device-batch-size=16 \
    --val-every=0 \
    --save-every=25 \
    --run=dummy

echo "=== EVALUATION ==="

python -u -m scripts.evaluate \
    --model sft:d24_exp02_deep \
    --output results/d24_exp02_deep.json

echo "=== EXP02 COMPLETE ==="