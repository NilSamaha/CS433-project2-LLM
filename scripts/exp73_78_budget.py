"""Read-only parent, lineage, evaluation and strict budget guards for Exp73–78."""

import json
import math
from pathlib import Path
import sys

from scripts.plan_budget import build_model, stage_cost

LIMIT = 3e18
MARGIN = 1.2
MIXTURE = "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1"
BASE_48 = "d12_exp48_code_heavy_long_base"
BASE_61 = "d12_exp61_code_heavy_7000_base"
BASE_66 = "d10_exp66_code_heavy_compute_matched_base"
CODE_69 = "d12_exp69_sft50_code_rl_5m"
SPECS = {
    73: (BASE_48, 5040, 12, 768, 40, "d12_exp73_sft40"),
    74: (BASE_48, 5040, 12, 768, 60, "d12_exp74_sft60"),
    75: (BASE_48, 5040, 12, 768, 70, "d12_exp75_sft70"),
    77: (BASE_61, 7000, 12, 768, 50, "d12_exp77_exp61_sft50"),
    78: (BASE_66, 7894, 10, 640, 50, "d10_exp78_exp66_sft50"),
}
OBSERVED = (
    ("d12_exp69_sft50_sft", "d12_exp69_sft50_math_rl_30m", "d12_exp61_code_heavy_7000_sft", "d12_exp61_code_heavy_7000_math_rl_30m", "d10_exp66_code_heavy_compute_matched_sft", "d10_exp66_code_heavy_compute_matched_math_rl_30m"),
    ("d12_exp69_sft50_math_rl_30m", "d12_exp69_sft50_code_rl_5m", "d12_exp61_code_heavy_7000_math_rl_30m", "d12_exp61_code_heavy_7000_code_rl_5m", "d10_exp66_code_heavy_compute_matched_math_rl_30m", "d10_exp66_code_heavy_compute_matched_code_rl_5m"),
)


def report(tag):
    value = json.loads((Path("results") / f"{tag}.json").read_text(encoding="utf-8"))
    config = value["config"]
    assert value["suite"] == "data/val" and value["summary"]["num_problems"] == 638
    assert (config["num_samples"], config["temperature"], config["max_new_tokens"],
            config["math_aggregation"], config["code_selection"]) == (1, 0.0, 512, "first", "first")
    return value


def model_for(exp):
    depth = 12 if exp == 76 else SPECS[exp][2]
    model = build_model({"depth": depth, "aspect_ratio": 64, "head_dim": 128,
                         "max_seq_len": 1024, "window_pattern": "L"})
    if exp != 76:
        assert model.config.n_embd == SPECS[exp][3]
    return model


def observed_costs(model):
    ratio = model.estimate_flops() / build_model({}).estimate_flops()
    result = []
    for entries in OBSERVED:
        deltas = [report(entries[i + 1])["budget"]["total_flops"] -
                  report(entries[i])["budget"]["total_flops"]
                  for i in range(0, len(entries), 2)]
        assert all(delta > 0 for delta in deltas)
        # The d10 observation is already on the smaller architecture; use it
        # directly for d10 and scale d12 observations by analytical FLOPs/token.
        result.append(max(max(deltas[:2]) * ratio, deltas[2] if model.config.n_layer == 10 else 0))
    return tuple(result)


def base_cost(exp, model):
    tag, step, *_ = SPECS[exp]
    expected = stage_cost({"stage": "pretraining", "steps": step,
                           "batch_size": 512}, model)[1]
    source = "d12_exp48_code_heavy_long_sft" if tag == BASE_48 else tag
    parent = report(source)
    actual = parent["budget"]["pretrain_flops"]
    assert math.isclose(actual, expected, rel_tol=1e-9)
    assert parent["model"] == (f"sft:{source}:85" if tag == BASE_48
                                else f"base:{tag}:{step}")
    return actual


def costs(exp):
    model = model_for(exp)
    if exp == 76:
        parent = report(CODE_69)
        assert parent["model"] == f"rl:{CODE_69}"
        parent_cost = parent["budget"]["total_flops"]
        planned = stage_cost({"stage": "rl", "code_tokens": 2_500_000}, model)[1]
        conservative = max(planned, observed_costs(model)[1] / 2)
        return parent_cost, 0, (planned,), (conservative,)
    _tag, _step, _depth, _width, sft_steps, _prefix = SPECS[exp]
    parent_cost = base_cost(exp, model)
    sft = stage_cost({"stage": "sft", "steps": sft_steps, "batch_size": 512}, model)[1]
    planned = (stage_cost({"stage": "rl", "math_tokens": 30_000_000}, model)[1],
               stage_cost({"stage": "rl", "code_tokens": 5_000_000}, model)[1])
    observed = observed_costs(model)
    conservative = tuple(max(p, o) for p, o in zip(planned, observed))
    return parent_cost, sft, planned, conservative


def preflight(exp):
    parent, sft, planned, conservative = costs(exp)
    official = parent + sft + sum(planned)
    guarded = parent + sft + MARGIN * sum(conservative)
    assert guarded < LIMIT, "Insufficient strict 3e18 FLOP headroom"
    print(f"Exp{exp} preflight: parent {parent:.6e}; SFT {sft:.6e}; "
          f"official {official:.6e}; guarded {guarded:.6e}; "
          f"strict headroom {LIMIT - guarded:.6e} FLOPs")


def checkpoint(base_dir, kind, tag, expected_step=None):
    folder = {"base": "base_checkpoints", "sft": "chatsft_checkpoints",
              "rl": "chatrl_checkpoints"}[kind]
    path = Path(base_dir) / folder / tag
    steps = [int(file.stem.split("_")[-1]) for file in path.glob("model_*.pt")]
    assert steps, f"No checkpoint in {path}"
    step = max(steps)
    assert expected_step is None or step == expected_step
    meta = json.loads((path / f"meta_{step:06d}.json").read_text(encoding="utf-8"))
    assert meta.get("step", step) == step
    assert (path / f"model_{step:06d}.pt").is_file()
    return path, step, meta


def check_config(meta, model):
    config = meta["model_config"]
    assert (config["n_layer"], config["n_embd"], config["n_head"],
            config["sequence_len"], config["window_pattern"]) == (
                model.config.n_layer, model.config.n_embd, model.config.n_head, 1024, "L")


def check_ledger(ledger, result):
    stages = ledger["stages"]
    assert stages and ledger["train_flops"] < LIMIT
    assert math.isclose(sum(stage["flops"] for stage in stages), ledger["train_flops"], rel_tol=1e-9)
    budget = result["budget"]
    assert math.isclose(ledger["train_flops"], budget["total_flops"], rel_tol=1e-9)
    for field, stage_name in (("pretrain_flops", "base_train"), ("sft_flops", "sft"),
                              ("rl_flops", "rl")):
        charged = sum(stage["flops"] for stage in stages if stage["stage"] == stage_name)
        assert math.isclose(charged, budget[field], rel_tol=1e-9, abs_tol=1)
    return stages


def headroom(actual, remaining):
    assert actual + remaining < LIMIT, "Insufficient remaining training budget"


def verify_base(exp, base_dir):
    assert exp in SPECS
    tag, step, _depth, _width, sft_steps, _prefix = SPECS[exp]
    model = model_for(exp)
    path, actual_step, meta = checkpoint(base_dir, "base", tag, step)
    assert actual_step == step and (path / f"optim_{step:06d}_rank0.pt").is_file()
    check_config(meta, model)
    ledger = meta["compute_ledger"]
    stages = ledger["stages"]
    assert len(stages) == 1 and stages[0]["stage"] == "base_train"
    assert stages[0]["model_tag"] == tag and stages[0]["step"] == step
    assert meta["batch_size"] == 512 and meta["device_batch_size"] == 32
    assert meta["mixture"] == {"finemath": 0.3, "codeparrot": 0.7}
    source = "d12_exp48_code_heavy_long_sft" if tag == BASE_48 else tag
    parent_report = report(source)
    assert math.isclose(ledger["train_flops"], parent_report["budget"]["pretrain_flops"], rel_tol=1e-9)
    assert math.isclose(ledger["train_flops"], base_cost(exp, model), rel_tol=1e-9)
    for name in ("finemath", "codeparrot"):
        manifest = json.loads((Path(base_dir) / "data" / name / "manifest.json").read_text(encoding="utf-8"))
        assert stages[0]["data"]["pretrain"][name] == manifest["fingerprint"], f"Changed source: {name}"
    parent, sft, _planned, conservative = costs(exp)
    headroom(ledger["train_flops"], sft + MARGIN * sum(conservative))
    print(f"Verified base:{tag}:{step}; inherited {parent:.6e} FLOPs")
    return step


def verify_code69_parent(base_dir):
    tag = CODE_69
    path, step, meta = checkpoint(base_dir, "rl", tag)
    check_config(meta, model_for(76))
    result = report(tag)
    assert result["model"] == f"rl:{tag}"
    stages = check_ledger(meta["compute_ledger"], result)
    expected = [BASE_48, "d12_exp69_sft50_sft", "d12_exp69_sft50_math_rl_30m", tag]
    assert len(stages) == 4 and [s["model_tag"] for s in stages] == expected
    assert [s["stage"] for s in stages] == ["base_train", "sft", "rl", "rl"]
    assert stages[0]["step"] == 5040 and stages[1]["step"] == 50
    assert stages[1]["parent"] == f"base:{BASE_48}:5040"
    assert stages[2]["parent"] == f"sft:{expected[1]}:50"
    assert stages[3]["parent"] == f"rl:{expected[2]}:{stages[2]['step']}"
    assert stages[3]["step"] == step
    assert math.isclose(sum(s["flops"] for s in stages[:-1]),
                        report(expected[2])["budget"]["total_flops"], rel_tol=1e-9)
    assert math.isclose(sum(s["flops"] for s in stages[:2]),
                        report(expected[1])["budget"]["total_flops"], rel_tol=1e-9)
    _parent, _sft, _planned, conservative = costs(76)
    headroom(meta["compute_ledger"]["train_flops"], MARGIN * sum(conservative))
    print(f"Verified intermediate rl:{tag}:{step} (not final math RL); "
          f"inherited {meta['compute_ledger']['train_flops']:.6e} FLOPs", file=sys.stderr)
    print(step)


def verify_stage(exp, base_dir, kind, tag, parent, expected_step):
    assert exp in SPECS or exp == 76
    model = model_for(exp)
    checkpoint_kind = "sft" if kind == "sft" else "rl"
    path, step, meta = checkpoint(base_dir, checkpoint_kind, tag,
                                  None if expected_step == "any" else int(expected_step))
    check_config(meta, model)
    current = report(tag)
    assert current["model"] == (f"sft:{tag}:{step}" if kind == "sft" else f"rl:{tag}")
    stages = check_ledger(meta["compute_ledger"], current)
    if exp == 76:
        assert kind == "code" and tag == "d12_exp76_exp69_code_rl_2p5m"
        assert len(stages) == 5 and [s["model_tag"] for s in stages[:4]] == [
            BASE_48, "d12_exp69_sft50_sft", "d12_exp69_sft50_math_rl_30m", CODE_69]
        assert math.isclose(sum(s["flops"] for s in stages[:-1]),
                            report(CODE_69)["budget"]["total_flops"], rel_tol=1e-9)
        future = 0
    else:
        base_tag, base_step, _depth, _width, sft_steps, prefix = SPECS[exp]
        suffixes = {"sft": "_sft", "math": "_math_rl_30m", "code": "_code_rl_5m"}
        assert kind in suffixes and tag == prefix + suffixes[kind]
        count = {"sft": 2, "math": 3, "code": 4}[kind]
        expected_tags = [base_tag, prefix + "_sft", prefix + "_math_rl_30m", prefix + "_code_rl_5m"]
        assert len(stages) == count and [s["model_tag"] for s in stages] == expected_tags[:count]
        assert [s["stage"] for s in stages] == ["base_train", "sft"] + ["rl"] * (count - 2)
        assert stages[0]["step"] == base_step and stages[1]["step"] == sft_steps
        assert stages[1]["parent"] == f"base:{base_tag}:{base_step}"
        assert math.isclose(stages[0]["flops"], base_cost(exp, model), rel_tol=1e-9)
        assert math.isclose(stages[1]["flops"], stage_cost({"stage": "sft", "steps": sft_steps,
                                      "batch_size": 512}, model)[1], rel_tol=1e-9)
        if count >= 3:
            assert stages[2]["parent"] == f"sft:{prefix}_sft:{sft_steps}"
        if count == 4:
            assert stages[3]["parent"] == f"rl:{prefix}_math_rl_30m:{stages[2]['step']}"
        if kind == "sft":
            assert (path / f"optim_{step:06d}_rank0.pt").is_file()
            user = meta["user_config"]
            assert user["num_iterations"] == sft_steps and user["load_optimizer"] == 1
            assert (user["source"], user["model_tag"], user["model_step"]) == (
                "base", base_tag, base_step)
            assert user["mixture"] == MIXTURE
        _base, _sft, _planned, conservative = costs(exp)
        future = (conservative[0] + conservative[1] if kind == "sft"
                  else conservative[1] if kind == "math" else 0) * MARGIN
    last = stages[-1]
    assert last["model_tag"] == tag and last["step"] == step and last["parent"] == parent
    assert last["stage"] == checkpoint_kind
    headroom(meta["compute_ledger"]["train_flops"], future)
    print(f"Verified {checkpoint_kind}:{tag}:{step}; cumulative "
          f"{meta['compute_ledger']['train_flops']:.6e} FLOPs", file=sys.stderr)
    print(step)


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "preflight":
        preflight(int(sys.argv[2]))
    elif action == "base":
        verify_base(int(sys.argv[2]), sys.argv[3])
    elif action == "code69":
        verify_code69_parent(sys.argv[2])
    elif action == "stage":
        verify_stage(int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5],
                     sys.argv[6], sys.argv[7])
    else:
        raise ValueError(f"Unknown guard: {action}")
