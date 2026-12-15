#!/bin/bash
# Exp94, adapted from runs/baseline.sh. Run at the repository root with uv and CUDA.
# NANOCHAT_BASE_DIR=/path/to/empty/directory NPROC=1 bash runs/experiment.sh
set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat-exp94}"
NPROC="${NPROC:-1}"
case "$NPROC" in
    1|2|4|8|16) ;;
    *) echo "NPROC must divide the fixed 16 RL problems per step" >&2; exit 2 ;;
esac

# Never reuse existing training data, checkpoint directories or submission packages.
mkdir -p "$NANOCHAT_BASE_DIR"
shopt -s nullglob dotglob
contents=("$NANOCHAT_BASE_DIR"/*)
shopt -u nullglob dotglob
if (( ${#contents[@]} )); then
    echo "Set NANOCHAT_BASE_DIR to a fresh, empty directory" >&2
    exit 1
fi
work="$NANOCHAT_BASE_DIR/reproduction"
mkdir "$work"
out="$NANOCHAT_BASE_DIR/submission"
uv sync --locked --extra gpu
source .venv/bin/activate
python - "$NPROC" <<'PY'
import os, sys, torch
if not __debug__ or "RANK" in os.environ or torch.cuda.device_count() < int(sys.argv[1]):
    raise SystemExit("Use a single bash launcher, Python assertions enabled and at least NPROC CUDA devices")
PY
CUDA_VISIBLE_DEVICES="" python -m scripts.check_flops --depth 12 --max-seq-len 1024 --window-pattern L

python -m scripts.prepare_data --config configs/data/exp05_specialized.json
python -m scripts.prepare_data --rl
python -m scripts.tok_train

# Match the first 50 original-loader updates on CPU. No extra SFT model is trained.
python -m scripts.sft_token_census --output "$work/census.json" --replay-prefix "$work/prefix.json"
python -m scripts.exp83_feasibility --base-dir "$NANOCHAT_BASE_DIR" --census "$work/census.json" \
    --prefix-replay "$work/prefix.json" --output "$work/plan.json"

# Keep both stages on one rank so SFT inherits the complete optimizer and uses
# the exact packed order. The tags identify outputs created inside this fresh root.
base=d12_exp82_seed123_base
sft=d12_exp83_control_sft50
python -m scripts.base_train --depth=12 --aspect-ratio=64 --head-dim=128 --max-seq-len=1024 \
    --window-pattern=L --mixture=configs/mixtures/exp20_code_heavy.json --num-iterations=5040 \
    --batch-size=512 --device-batch-size=32 --init-seed=123 --log-packed-source-tokens \
    --model-tag="$base" --run=dummy

python -m scripts.chat_sft --source=base --model-tag="$base" --model-step=5040 \
    --load-optimizer=1 --require-optimizer-state=1 --output-tag="$sft" \
    --mixture=gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1 --num-iterations=50 \
    --batch-size=512 --device-batch-size=32 --warmdown-ratio=0.5 \
    --token-balanced-plan="$work/plan.json" --token-balanced-candidate=Exp83Control \
    --val-every=0 --save-every=25 --run=dummy

# Each RL invocation starts its own fixed optimizer and schedule. Training
# stops on a token target, so resolve actual steps from this run's checkpoints.
launch=(python -m)
if (( NPROC > 1 )); then
    launch=(torchrun --standalone --nproc_per_node="$NPROC" -m)
fi
source_kind=sft
parent="$sft"
step=50
train_rl_stage() {
    local tag="$1" math_tokens="$2" code_tokens="$3"
    "${launch[@]}" scripts.chat_rl --source="$source_kind" --model-tag="$parent" --model-step="$step" \
        --output-tag="$tag" --math-tokens="$math_tokens" --code-tokens="$code_tokens" --run=dummy
    step=$(python - "$tag" "$source_kind:$parent:$step" "$math_tokens" "$code_tokens" <<'PY'
import json, math, os, sys
from pathlib import Path
tag, parent, math_tokens, code_tokens = sys.argv[1:]
folder = Path(os.environ["NANOCHAT_BASE_DIR"]) / "chatrl_checkpoints" / tag
step = max(int(p.stem.split("_")[1]) for p in folder.glob("model_*.pt"))
ledger = json.loads((folder / f"meta_{step:06d}.json").read_text())["compute_ledger"]
stages = ledger["stages"]
last = stages[-1]
assert (folder / f"model_{step:06d}.pt").stat().st_size > 0
assert (last["stage"], last["model_tag"], last["step"], last["parent"]) == ("rl", tag, step, parent)
for domain, target in (("math", int(math_tokens)), ("code", int(code_tokens))):
    actual = last[domain + "_tokens"]
    assert (actual >= target if target else actual == 0)
assert len({s["uid"] for s in stages}) == len(stages)
assert 0 < ledger["train_flops"] <= 3e18 and math.isclose(ledger["train_flops"], sum(s["flops"] for s in stages))
print(step)
PY
)
    source_kind=rl
    parent="$tag"
}
train_rl_stage d12_exp83_control_math_rl_30m 30000000 0
train_rl_stage d12_exp84_exp83control_code_rl_2p5m 0 2500000
train_rl_stage d12_exp86_exp84_math_rl_2p5m 2500000 0
train_rl_stage d12_exp94_exp86_math_rl_1m 1000000 0

# Both official evaluations use the default single-device batch shape.
model="rl:$parent:$step"
python -m scripts.evaluate --model "$model" --output "$work/validation.json"
python -m scripts.make_submission --model "$model" --runner runs/experiment.sh \
    --data-card configs/exp94_data_card.json --out "$out"
python - "$out" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
manifest = json.loads((out / "data_manifest.json").read_text())
card = json.loads((out / "data_card.json").read_text())
if manifest["problems"] or len(manifest["sources"]) != 9 or card["data_flops"] != 0:
    raise SystemExit(f"Check packaged data sources: {manifest['problems']}")
if any(s["how_used"] == "<fill in>" for s in card["sources"]):
    raise SystemExit("Incomplete source description")
PY
python -m scripts.evaluate --submission "$out" --output "$work/packaged.json"
python - "$work" "$out" <<'PY'
import json, sys
from pathlib import Path
work, out = map(Path, sys.argv[1:])
raw, packaged = [json.loads((work / name).read_text()) for name in ("validation.json", "packaged.json")]
meta, = (out / "policy").glob("meta_*.json")
ledger = json.loads(meta.read_text())["compute_ledger"]
assert [s["stage"] for s in ledger["stages"]] == ["base_train", "sft", "rl", "rl", "rl", "rl"]
assert packaged["summary"]["num_problems"] == 638 and packaged["budget"]["within_budget"]
assert raw["budget"] == packaged["budget"] and raw["config"] == packaged["config"]
if raw["summary"]["subsets"] != packaged["summary"]["subsets"]:
    raise SystemExit("Packaged validation differs from the original checkpoint. Investigate before submission.")
print(f"Verified package: {out}")
PY
