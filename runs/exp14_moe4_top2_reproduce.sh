#!/bin/bash
# Full reproduction runner for a final Exp14 submission. Do not run this on the
# shared SCITAS data directory; runs/exp14_moe4_top2.sh uses prepared data.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
export OMP_NUM_THREADS=1
source .venv/bin/activate
mkdir -p results

python -m scripts.check_flops --depth 4 --max-seq-len 256 \
    --moe-experts 4 --moe-top-k 2 --moe-expert-hidden-multiplier 2
python -m scripts.plan_budget --depth 12 --aspect-ratio 64 --head-dim 128 \
    --max-seq-len 1024 --window-pattern L --moe-experts 4 \
    --moe-top-k 2 --moe-expert-hidden-multiplier 2 \
    --pretrain-tokens 1321205760 --sft-steps 85 --sft-batch-size 512
python -m scripts.prepare_data --config configs/data/exp05_specialized.json
python -m scripts.tok_train

python -u -m scripts.base_train \
    --depth=12 --aspect-ratio=64 --head-dim=128 --max-seq-len=1024 \
    --window-pattern=L --moe-experts=4 --moe-top-k=2 \
    --moe-expert-hidden-multiplier=2 \
    --mixture=configs/mixtures/exp05_specialized.json \
    --num-iterations=2520 --batch-size=512 --device-batch-size=16 \
    --model-tag=d12_exp14_moe4_top2 --run=dummy

python -u -m scripts.chat_sft \
    --model-tag=d12_exp14_moe4_top2 --output-tag=d12_exp14_moe4_top2 \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --batch-size=512 --device-batch-size=16 \
    --val-every=0 --save-every=25 --run=dummy

python -u -m scripts.evaluate --model sft:d12_exp14_moe4_top2 \
    --output results/d12_exp14_moe4_top2.json
python -m scripts.make_submission --model sft:d12_exp14_moe4_top2 \
    --runner runs/exp14_moe4_top2_reproduce.sh --out submission_exp14_moe4_top2
