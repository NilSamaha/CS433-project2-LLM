#!/bin/bash
# Single Kuma allocation: complete the CPU integrity phase before GPU evaluation.
#SBATCH --job-name=RN-exp86-complete-integrity-audit
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=exp86-audit-gpu-%j.log
set -euo pipefail
umask 077
repo_dir=${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)}
[[ -f "$repo_dir/scripts/exp86_audit.py" ]] || { echo "Missing Exp86 auditor" >&2; exit 1; }
if [[ ${AUDIT86_PATH_CHECK_ONLY:-0} == 1 ]]; then echo "$repo_dir"; exit 0; fi
cd "$repo_dir"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
export OMP_NUM_THREADS=1
source "$repo_dir/.venv/bin/activate"
run_id=${AUDIT86_RUN_ID:?Set a new audit run identifier for the combined CPU/GPU audit}
[[ $run_id =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Invalid audit identifier" >&2; exit 1; }
directory="$NANOCHAT_BASE_DIR/diagnostics/exp86-integrity/$run_id/gpu"
# Invoke the CPU helper directly, never via sbatch. set -e and the explicit
# status check prevent any GPU evaluation after a failed integrity/FLOP check.
if bash "$repo_dir/runs/audit_exp86_cpu.sh"; then
    :
else
    status=$?
    echo "CPU integrity phase failed (exit $status); evaluation will not start" >&2
    exit "$status"
fi
[[ -s "${directory%/gpu}/cpu/datasets.json" && -s "${directory%/gpu}/cpu/flops_check.txt" ]] || {
    echo "CPU audit must finish first" >&2; exit 1;
}
python -u -m scripts.exp86_audit gpu-check --output-dir "$directory"
parent_spec=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["parent_spec"])' "$directory/specs.json")
final_spec=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["final_spec"])' "$directory/specs.json")
parent_step=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["parent_step"])' "$directory/specs.json")
tokenizer_hash=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["tokenizer_sha256"])' "$directory/specs.json")
for label in before after; do
    if [[ $label == before ]]; then
        tag=d12_exp84_exp83control_code_rl_2p5m
        spec=$parent_spec
        expected_parent=rl:d12_exp83_control_math_rl_30m:772
    else
        tag=d12_exp86_exp84_math_rl_2p5m
        spec=$final_spec
        expected_parent="rl:d12_exp84_exp83control_code_rl_2p5m:$parent_step"
    fi
    # Fresh checkpoint loads: unchanged official CLI, then a separate raw capture.
    python -u -m scripts.evaluate --model "$spec" --batch-size=256 --device-type=cuda \
        --output "$directory/$tag.official.json" --save-outputs "$directory/$tag.official.records.jsonl"
    python -u -m scripts.rl_output_diagnostic capture --model "$spec" \
        --expected-result "results/$tag.json" --expected-parent "$expected_parent" \
        --expected-tokenizer-sha256 "$tokenizer_hash" --device-type=cuda --batch-size=256 \
        --output-prefix "$directory/$tag"
done
python -u -m scripts.exp86_audit analyze --output-dir "$directory"
echo "Raw responses, full references, review queues and paired bootstrap: $directory"
