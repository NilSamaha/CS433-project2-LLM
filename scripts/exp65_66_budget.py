"""Read-only FLOP and checkpoint guards for the compute-matched Exp65/66 pipelines."""

import json
import math
from pathlib import Path
import sys

from scripts.plan_budget import build_model, stage_cost

LIMIT = 3e18
RL_MARGIN = 1.2
REFERENCE_TAGS = (
    "d12_exp48_code_heavy_long_rl",
    "d12_exp58_exp48_code_rl_5m",
    "d12_exp59_exp58_math_rl_5m",
)
CONFIGS = {(8, 512): 13195, (10, 640): 7894}
SFT_STEPS = 85
GLOBAL_BATCH = 512
DEVICE_BATCH = 32
CONTEXT = 1024
RL_STAGES = ((30_000_000, 0), (0, 5_000_000), (5_000_000, 0))


def result(tag):
    data = json.loads((Path("results") / f"{tag}.json").read_text(encoding="utf-8"))
    assert data["suite"] == "data/val"
    assert data["summary"]["num_problems"] == 638
    assert data["config"]["num_samples"] == 1
    assert data["config"]["temperature"] == 0.0
    assert data["config"]["max_new_tokens"] == 512
    assert data["config"]["math_aggregation"] == "first"
    assert data["config"]["code_selection"] == "first"
    return data


def validate_config(depth, width, steps):
    assert CONFIGS.get((depth, width)) == steps, "Unsupported architecture or pretraining horizon"
    model = build_model({"depth": depth, "aspect_ratio": 64, "head_dim": 128,
                         "max_seq_len": CONTEXT, "window_pattern": "L"})
    assert model.config.n_embd == width
    assert GLOBAL_BATCH % DEVICE_BATCH == 0
    return model


def costs(depth, width, steps):
    model = validate_config(depth, width, steps)
    reference = [result(tag)["budget"] for tag in REFERENCE_TAGS]
    observed = (
        reference[0]["rl_flops"],
        reference[1]["total_flops"] - reference[0]["total_flops"],
        reference[2]["total_flops"] - reference[1]["total_flops"],
    )
    assert all(value > 0 for value in observed)
    reference_flops = build_model({}).estimate_flops()
    ratio = model.estimate_flops() / reference_flops
    planned = tuple(stage_cost({"stage": "rl", "math_tokens": math_tokens,
                                 "code_tokens": code_tokens}, model)[1]
                    for math_tokens, code_tokens in RL_STAGES)
    conservative = tuple(max(plan, actual * ratio)
                         for plan, actual in zip(planned, observed))
    pretrain = stage_cost({"stage": "pretraining", "steps": steps,
                           "batch_size": GLOBAL_BATCH}, model)[1]
    sft = stage_cost({"stage": "sft", "steps": SFT_STEPS,
                      "batch_size": GLOBAL_BATCH}, model)[1]
    return model, pretrain, sft, planned, conservative, reference[2]["total_flops"]


def preflight(mixture_path, depth, width, steps, batch, device_batch):
    mixture = json.loads(Path(mixture_path).read_text(encoding="utf-8"))
    assert mixture["sources"] == {"finemath": 0.3, "codeparrot": 0.7}
    assert (batch, device_batch) == (GLOBAL_BATCH, DEVICE_BATCH)
    model, pretrain, sft, planned, conservative, target = costs(depth, width, steps)
    official = pretrain + sft + sum(planned)
    guarded = pretrain + sft + RL_MARGIN * sum(conservative)
    assert guarded < LIMIT, "Insufficient budget with RL overshoot margin"
    assert abs(guarded - target) / target < 0.001, "Not approximately compute matched to Exp59"
    print(f"Preflight: d{depth}/{width}; batch {batch}; device batch {device_batch}; "
          f"gradient accumulation {batch // device_batch}; official {official:.6e}; "
          f"20% observed-RL margin {guarded:.6e}; Exp59 actual {target:.6e} FLOPs")
    print(f"Source targets: FineMath {steps * batch * CONTEXT * 0.3:.0f}; "
          f"CodeParrot {steps * batch * CONTEXT * 0.7:.0f} packed training slots")


def verify(kind, tag, parent, expected_step, future, base_dir, depth, width, steps):
    model, _pretrain, sft, _planned, conservative, _target = costs(depth, width, steps)
    folder = {"base": "base_checkpoints", "sft": "chatsft_checkpoints",
              "rl": "chatrl_checkpoints"}[kind]
    checkpoint = Path(base_dir) / folder / tag
    saved_steps = [int(path.stem.split("_")[-1]) for path in checkpoint.glob("model_*.pt")]
    assert saved_steps, f"No checkpoint in {checkpoint}"
    step = max(saved_steps)
    assert expected_step == "any" or step == int(expected_step)
    meta = json.loads((checkpoint / f"meta_{step:06d}.json").read_text(encoding="utf-8"))
    report = result(tag)
    config, ledger = meta["model_config"], meta["compute_ledger"]
    last = ledger["stages"][-1]
    assert meta.get("step", step) == step
    assert (config["n_layer"], config["n_embd"], config["sequence_len"],
            config["n_head"], config["window_pattern"]) == (
                depth, width, CONTEXT, width // 128, "L")
    assert last["stage"] == {"base": "base_train", "sft": "sft", "rl": "rl"}[kind]
    assert last["model_tag"] == tag and last["step"] == step
    assert kind == "base" or last["parent"] == parent
    if kind == "base":
        assert meta["batch_size"] == GLOBAL_BATCH
        assert meta["device_batch_size"] == DEVICE_BATCH
        assert meta["user_config"]["num_iterations"] == steps
        assert meta["user_config"]["log_packed_source_tokens"] is True
        assert meta["mixture"] == {"finemath": 0.3, "codeparrot": 0.7}
        packed = meta["dataloader_state_dict"]["packed_tokens"]
        assert set(packed) == {"finemath", "codeparrot"}
        assert sum(packed.values()) == steps * GLOBAL_BATCH * CONTEXT
        epochs = {name: state["epoch"] for name, state in
                  meta["dataloader_state_dict"]["sources"].items()}
        print(f"Packed source tokens: {packed}; source epochs: {epochs}", file=sys.stderr)
    spec = f"{kind}:{tag}" + (f":{step}" if kind != "rl" else "")
    assert report["model"] == spec
    assert math.isclose(ledger["train_flops"], report["budget"]["total_flops"], rel_tol=1e-9)
    assert math.isclose(sum(stage["flops"] for stage in ledger["stages"]),
                        ledger["train_flops"], rel_tol=1e-9)
    for category, label in (("pretrain_flops", "base_train"),
                            ("sft_flops", "sft"), ("rl_flops", "rl")):
        charged = sum(stage["flops"] for stage in ledger["stages"]
                      if stage["stage"] == label)
        assert math.isclose(charged, report["budget"][category], rel_tol=1e-9,
                            abs_tol=1), f"{category} does not match inherited ledger"
    flags = tuple(map(int, future))
    assert len(flags) == 4 and all(flag in (0, 1) for flag in flags)
    remaining = flags[0] * sft + RL_MARGIN * sum(
        flag * cost for flag, cost in zip(flags[1:], conservative))
    assert ledger["train_flops"] + remaining < LIMIT, "Insufficient remaining training budget"
    print(f"Verified {kind}:{tag}:{step}; ledger {ledger['train_flops']:.6e}; "
          f"remaining with RL margin {remaining:.6e}", file=sys.stderr)
    print(step)


if __name__ == "__main__":
    if sys.argv[1] == "preflight":
        preflight(sys.argv[2], *map(int, sys.argv[3:8]))
    elif sys.argv[1] == "verify":
        verify(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5],
               sys.argv[6:10], sys.argv[10], *map(int, sys.argv[11:14]))
    else:
        raise ValueError(f"Unknown budget check: {sys.argv[1]}")
