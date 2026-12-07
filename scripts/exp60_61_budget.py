"""Read-only budget and ledger guards for the long Exp60/61 pipeline."""

import json
import math
import sys
from pathlib import Path

from scripts.plan_budget import build_model, stage_cost

LIMIT = 3e18
MARGIN = 1.2
REFERENCE_TAGS = (
    "d12_exp48_code_heavy_long_rl",
    "d12_exp40_exp20_math_rl_30m",
    "d12_exp46_exp40_code_rl_5m",
    "d12_exp52_exp46_math_rl_5m",
)


def result(tag):
    data = json.loads((Path("results") / f"{tag}.json").read_text(encoding="utf-8"))
    assert data["suite"] == "data/val"
    assert data["summary"]["num_problems"] == 638
    assert data["config"]["num_samples"] == 1
    assert data["config"]["temperature"] == 0.0
    return data


def costs():
    model = build_model({})
    sft = stage_cost({"stage": "sft", "steps": 85, "batch_size": 512}, model)[1]
    planned = (
        stage_cost({"stage": "rl", "math_tokens": 30_000_000}, model)[1],
        stage_cost({"stage": "rl", "code_tokens": 5_000_000}, model)[1],
        stage_cost({"stage": "rl", "math_tokens": 5_000_000}, model)[1],
    )
    exp48, exp40, exp46, exp52 = (result(tag)["budget"] for tag in REFERENCE_TAGS)
    observed = (
        exp48["rl_flops"],
        exp46["total_flops"] - exp40["total_flops"],
        exp52["total_flops"] - exp46["total_flops"],
    )
    assert all(value > 0 for value in observed)
    return model, sft, planned, tuple(map(max, zip(planned, observed)))


def preflight(mixture_path, steps):
    mixture = json.loads(Path(mixture_path).read_text(encoding="utf-8"))
    assert mixture["sources"] == {"finemath": 0.3, "codeparrot": 0.7}
    assert steps in (6300, 7000)
    model, sft, planned, conservative = costs()
    base = stage_cost({"stage": "pretraining", "steps": steps, "batch_size": 512}, model)[1]
    official = base + sft + sum(planned)
    observed = base + sft + sum(conservative)
    guarded = base + sft + MARGIN * sum(conservative)
    assert guarded < LIMIT, "Insufficient budget with RL overshoot margin"
    print(f"Preflight: official {official:.6e}; observed-cost {observed:.6e}; "
          f"20% RL margin {guarded:.6e} FLOPs")


def verify(kind, tag, parent, expected_step, future, base_dir):
    folder = {"base": "base_checkpoints", "sft": "chatsft_checkpoints",
              "rl": "chatrl_checkpoints"}[kind]
    checkpoint = Path(base_dir) / folder / tag
    steps = [int(path.stem.split("_")[-1]) for path in checkpoint.glob("model_*.pt")]
    assert steps, f"No checkpoint in {checkpoint}"
    step = max(steps)
    assert expected_step == "any" or step == int(expected_step)
    meta = json.loads((checkpoint / f"meta_{step:06d}.json").read_text(encoding="utf-8"))
    report = result(tag)
    config, ledger = meta["model_config"], meta["compute_ledger"]
    last = ledger["stages"][-1]
    assert meta.get("step", step) == step
    assert (config["n_layer"], config["n_embd"], config["sequence_len"],
            config["n_head"], config["window_pattern"]) == (12, 768, 1024, 6, "L")
    assert last["stage"] == {"base": "base_train", "sft": "sft", "rl": "rl"}[kind]
    assert last["model_tag"] == tag and last["step"] == step
    assert kind == "base" or last["parent"] == parent
    spec = f"{kind}:{tag}" + (f":{step}" if kind != "rl" else "")
    assert report["model"] == spec
    assert math.isclose(ledger["train_flops"], report["budget"]["total_flops"], rel_tol=1e-9)
    assert math.isclose(sum(stage["flops"] for stage in ledger["stages"]),
                        ledger["train_flops"], rel_tol=1e-9)
    model, sft, _planned, conservative = costs()
    flags = tuple(map(int, future))
    assert len(flags) == 4 and all(flag in (0, 1) for flag in flags)
    remaining = flags[0] * sft + MARGIN * sum(
        flag * cost for flag, cost in zip(flags[1:], conservative))
    assert ledger["train_flops"] + remaining < LIMIT, "Insufficient remaining training budget"
    print(f"Verified {kind}:{tag}:{step}; ledger {ledger['train_flops']:.6e}; "
          f"remaining with RL margin {remaining:.6e}", file=sys.stderr)
    print(step)


if __name__ == "__main__":
    if sys.argv[1] == "preflight":
        preflight(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] == "verify":
        verify(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5],
               sys.argv[6:10], sys.argv[10])
    else:
        raise ValueError(f"Unknown budget check: {sys.argv[1]}")
