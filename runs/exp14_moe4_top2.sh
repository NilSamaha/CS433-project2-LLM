#!/bin/bash
#SBATCH --job-name=RN-exp14
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=exp14-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source "$HOME/projects/CS433-project2-LLM/.venv/bin/activate"
mkdir -p results

test -d "$NANOCHAT_BASE_DIR/tokenizer"
for source in fineweb finemath codeparrot; do
    test -f "$NANOCHAT_BASE_DIR/data/$source/manifest.json"
done
for source in gsm8k mbpp tinygsm smoltalk; do
    test -f "$NANOCHAT_BASE_DIR/data/sft/$source/manifest.json"
done

python -m scripts.check_flops --depth 4 --max-seq-len 256 \
    --moe-experts 4 --moe-top-k 2 --moe-expert-hidden-multiplier 2
python -m scripts.plan_budget --depth 12 --aspect-ratio 64 --head-dim 128 \
    --max-seq-len 1024 --window-pattern L --moe-experts 4 \
    --moe-top-k 2 --moe-expert-hidden-multiplier 2 \
    --pretrain-tokens 1321205760 --sft-steps 85 --sft-batch-size 512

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
