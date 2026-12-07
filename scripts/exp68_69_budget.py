"""Read-only checkpoint and budget guards for the Exp68/69 SFT-duration runs."""

import json
import math
import sys
from pathlib import Path

from scripts.plan_budget import build_model, stage_cost


LIMIT = 3e18
MARGIN = 1.2
BASE_TAG = "d12_exp48_code_heavy_long_base"
REFERENCE_TAGS = (
    "d12_exp48_code_heavy_long_sft",
    "d12_exp48_code_heavy_long_rl",
    "d12_exp58_exp48_code_rl_5m",
    "d12_exp59_exp58_math_rl_5m",
)


def result(tag):
    report = json.loads((Path("results") / f"{tag}.json").read_text(encoding="utf-8"))
    assert report["suite"] == "data/val"
    assert report["summary"]["num_problems"] == 638
    assert report["config"]["num_samples"] == 1
    assert report["config"]["temperature"] == 0.0
    assert report["config"]["max_new_tokens"] == 512
    return report


def costs(steps):
    assert steps in (25, 50), "Only independently trained 25/50-step SFT runs are supported"
    model = build_model({})
    base = stage_cost({"stage": "pretraining", "steps": 5040, "batch_size": 512}, model)[1]
    sft = stage_cost({"stage": "sft", "steps": steps, "batch_size": 512}, model)[1]
    planned = (
        stage_cost({"stage": "rl", "math_tokens": 30_000_000}, model)[1],
        stage_cost({"stage": "rl", "code_tokens": 5_000_000}, model)[1],
        stage_cost({"stage": "rl", "math_tokens": 5_000_000}, model)[1],
    )
    refs = [result(tag) for tag in REFERENCE_TAGS]
    totals = [r["budget"]["total_flops"] for r in refs]
    assert refs[0]["model"] == "sft:d12_exp48_code_heavy_long_sft:85"
    assert refs[1]["model"] == "rl:d12_exp48_code_heavy_long_rl"
    assert refs[2]["model"] == "rl:d12_exp58_exp48_code_rl_5m"
    assert refs[3]["model"] == "rl:d12_exp59_exp58_math_rl_5m"
    assert math.isclose(base, refs[0]["budget"]["pretrain_flops"], rel_tol=1e-9)
    observed = tuple(right - left for left, right in zip(totals, totals[1:]))
    assert all(value > 0 for value in observed)
    conservative = tuple(max(p, o) for p, o in zip(planned, observed))
    return base, sft, planned, conservative


def preflight(steps):
    base, sft, planned, conservative = costs(steps)
    official = base + sft + sum(planned)
    guarded = base + sft + MARGIN * sum(conservative)
    assert guarded < LIMIT, "Insufficient cumulative budget for full pipeline"
    print(f"Preflight SFT {steps}: official {official:.6e}; "
          f"20% RL margin {guarded:.6e} FLOPs")


def _checkpoint(base_dir, kind, tag):
    folder = {"base": "base_checkpoints", "sft": "chatsft_checkpoints",
              "math": "chatrl_checkpoints", "code": "chatrl_checkpoints",
              "final": "chatrl_checkpoints"}[kind]
    path = Path(base_dir) / folder / tag
    steps = [int(file.stem.split("_")[-1]) for file in path.glob("model_*.pt")]
    assert steps, f"No model checkpoint in {path}"
    step = max(steps)
    meta = json.loads((path / f"meta_{step:06d}.json").read_text(encoding="utf-8"))
    assert meta.get("step", step) == step
    config = meta["model_config"]
    assert (config["n_layer"], config["n_embd"], config["sequence_len"],
            config["n_head"], config["window_pattern"]) == (12, 768, 1024, 6, "L")
    return path, step, meta


def _check_ledger(ledger, base):
    stages = ledger["stages"]
    assert stages and stages[0]["stage"] == "base_train"
    assert stages[0]["model_tag"] == BASE_TAG and stages[0]["step"] == 5040
    assert math.isclose(stages[0]["flops"], base, rel_tol=1e-9)
    assert math.isclose(sum(stage["flops"] for stage in stages),
                        ledger["train_flops"], rel_tol=1e-9)
    return stages


def _headroom(actual, future, conservative):
    assert len(future) == 3 and all(flag in (0, 1) for flag in future)
    remaining = MARGIN * sum(flag * cost for flag, cost in zip(future, conservative))
    assert actual + remaining < LIMIT, "Insufficient remaining training budget"


def verify_parent(base_dir, steps):
    base, sft, _planned, conservative = costs(steps)
    path, step, meta = _checkpoint(base_dir, "base", BASE_TAG)
    assert step == 5040
    assert (path / "optim_005040_rank0.pt").is_file(), "Missing base optimizer state"
    ledger = meta["compute_ledger"]
    stages = _check_ledger(ledger, base)
    assert len(stages) == 1 and math.isclose(ledger["train_flops"], base, rel_tol=1e-9)
    fingerprints = stages[0]["data"]["pretrain"]
    for name in ("finemath", "codeparrot"):
        manifest = json.loads((Path(base_dir) / "data" / name / "manifest.json").read_text(encoding="utf-8"))
        assert fingerprints[name] == manifest["fingerprint"], f"Changed source: {name}"
    original = json.loads((Path(base_dir) / "chatsft_checkpoints" /
                           "d12_exp48_code_heavy_long_sft" / "meta_000085.json").read_text(encoding="utf-8"))
    original_stages = _check_ledger(original["compute_ledger"], base)
    assert len(original_stages) == 2 and original_stages[1]["stage"] == "sft"
    assert original_stages[1]["step"] == 85
    assert original_stages[1]["parent"] == f"base:{BASE_TAG}:5040"
    assert math.isclose(original["compute_ledger"]["train_flops"],
                        result(REFERENCE_TAGS[0])["budget"]["total_flops"], rel_tol=1e-9)
    assert original["user_config"]["mixture"] == "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1"
    for name in ("gsm8k", "mbpp", "tinygsm", "smoltalk"):
        manifest = json.loads((Path(base_dir) / "data" / "sft" / name /
                               "manifest.json").read_text(encoding="utf-8"))
        assert original_stages[1]["data"]["sft"][name] == manifest["fingerprint"], f"Changed SFT source: {name}"
    _headroom(ledger["train_flops"] + sft, (1, 1, 1), conservative)
    print(f"Verified base:{BASE_TAG}:5040 and optimizer; inherited {base:.6e} FLOPs")


def verify_stage(base_dir, steps, kind, tag, parent, expected_step, future):
    base, sft_cost, _planned, conservative = costs(steps)
    path, step, meta = _checkpoint(base_dir, kind, tag)
    assert expected_step == "any" or step == int(expected_step)
    report = result(tag)
    ledger = meta["compute_ledger"]
    stages = _check_ledger(ledger, base)
    expected_count = {"sft": 2, "math": 3, "code": 4, "final": 5}[kind]
    assert len(stages) == expected_count
    suffix = {"sft": "_sft", "math": "_math_rl_30m", "code": "_code_rl_5m",
              "final": "_final_math_rl_5m"}[kind]
    assert tag.endswith(suffix)
    prefix = tag[:-len(suffix)]
    assert prefix == {25: "d12_exp68_sft25", 50: "d12_exp69_sft50"}[steps]
    expected_tags = [BASE_TAG, f"{prefix}_sft", f"{prefix}_math_rl_30m",
                     f"{prefix}_code_rl_5m", f"{prefix}_final_math_rl_5m"]
    assert [stage["model_tag"] for stage in stages] == expected_tags[:expected_count]
    assert [stage["stage"] for stage in stages] == ["base_train", "sft"] + ["rl"] * (expected_count - 2)
    stage_kind = "sft" if kind == "sft" else "rl"
    last = stages[-1]
    assert last["stage"] == stage_kind and last["model_tag"] == tag and last["step"] == step
    assert last["parent"] == parent
    assert stages[1]["stage"] == "sft" and stages[1]["step"] == steps
    assert stages[1]["parent"] == f"base:{BASE_TAG}:5040"
    assert math.isclose(stages[1]["flops"], sft_cost, rel_tol=1e-9)
    if kind == "sft":
        assert (path / f"optim_{step:06d}_rank0.pt").is_file(), "Missing SFT optimizer state"
        user = meta["user_config"]
        assert user["num_iterations"] == steps and user["load_optimizer"] == 1
        assert (user["source"], user["model_tag"], user["model_step"]) == ("base", BASE_TAG, 5040)
        assert user["mixture"] == "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1"
    for i in range(2, len(stages)):
        previous = stages[i - 1]
        previous_kind = "sft" if i == 2 else "rl"
        assert stages[i]["parent"] == f"{previous_kind}:{previous['model_tag']}:{previous['step']}"
    assert report["model"] == f"{stage_kind}:{tag}" + (f":{step}" if kind == "sft" else "")
    budget = report["budget"]
    assert math.isclose(ledger["train_flops"], budget["total_flops"], rel_tol=1e-9)
    assert math.isclose(budget["pretrain_flops"], base, rel_tol=1e-9)
    assert math.isclose(budget["sft_flops"], sft_cost, rel_tol=1e-9)
    assert math.isclose(budget["rl_flops"], sum(s["flops"] for s in stages[2:]), rel_tol=1e-9, abs_tol=1)
    _headroom(ledger["train_flops"], future, conservative)
    print(f"Verified {stage_kind}:{tag}:{step}; cumulative {ledger['train_flops']:.6e} FLOPs",
          file=sys.stderr)
    print(step)


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "preflight":
        preflight(int(sys.argv[2]))
    elif action == "parent":
        verify_parent(sys.argv[2], int(sys.argv[3]))
    elif action == "stage":
        verify_stage(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5],
                     sys.argv[6], sys.argv[7], tuple(map(int, sys.argv[8:11])))
    else:
        raise ValueError(f"Unknown check: {action}")
