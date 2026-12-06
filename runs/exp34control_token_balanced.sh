#!/bin/bash
#SBATCH --job-name=RN-exp34ctl
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=exp34ctl-%j.log
set -euo pipefail
candidate=Exp34Control
sft_tag=d12_exp34control_token_balanced
rl_tag=d12_exp34control_math_rl_30m
source "$(dirname "${BASH_SOURCE[0]}")/exp34_sft_rl_common.sh"
