#!/bin/bash
# CPU phase helper for audit_exp86_gpu.sh. When run via bash inside that job,
# these directives do not create another allocation. Standalone submission on
# Kuma also requires a GPU under QoS academic; prefer the combined runner.
#SBATCH --job-name=RN-exp86-provenance-data-audit
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=exp86-audit-cpu-%j.log
set -euo pipefail
umask 077
repo_dir=${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)}
[[ -f "$repo_dir/scripts/exp86_audit.py" ]] || { echo "Missing Exp86 auditor" >&2; exit 1; }
if [[ ${AUDIT86_PATH_CHECK_ONLY:-0} == 1 ]]; then echo "$repo_dir"; exit 0; fi
cd "$repo_dir"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
export OMP_NUM_THREADS=1
source "$repo_dir/.venv/bin/activate"
run_id=${AUDIT86_RUN_ID:?Set a new audit run identifier}
[[ $run_id =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Invalid audit identifier" >&2; exit 1; }
directory="$NANOCHAT_BASE_DIR/diagnostics/exp86-integrity/$run_id/cpu"
python -u -m scripts.exp86_audit cpu --base-dir "$NANOCHAT_BASE_DIR" --output-dir "$directory"
python -u -m scripts.check_flops --depth=12 --aspect-ratio=64 --head-dim=128 --max-seq-len=1024 --window-pattern=L \
    > "$directory/flops_check.txt" 2>&1
sacct -j 5244325,5247719,5250981,5259338,5259504 \
    --format=JobID,JobName,State,ExitCode,Elapsed,AllocTRES --parsable2 > "$directory/sacct.txt" || true
echo "CPU audit evidence: $directory"
