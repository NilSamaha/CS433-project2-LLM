"""Read-only reference, budget, and checkpoint guards for the Exp69 seed replication."""

import argparse
import hashlib
import json
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path

from scripts.evaluate import OFFICIAL_CONFIG
from scripts.plan_budget import build_model, stage_cost


LIMIT = 3e18
BASE = "d12_exp82_seed123_base"
SFT = "d12_exp82_seed123_sft50"
MATH = "d12_exp82_seed123_math_rl_30m"
CODE = "d12_exp82_seed123_code_rl_5m"
TAGS = (BASE, SFT, MATH, CODE)
REFERENCE = (
    ("base", "d12_exp48_code_heavy_long_base", 5040),
    ("sft", "d12_exp48_code_heavy_long_sft", 85),
    ("sft", "d12_exp69_sft50_sft", 50),
    ("rl", "d12_exp69_sft50_math_rl_30m", 757),
    ("rl", "d12_exp69_sft50_code_rl_5m", 105),
)
MIXTURE = "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1"
SOURCES = {"pretrain": ("finemath", "codeparrot"),
           "sft": ("gsm8k", "mbpp", "tinygsm", "smoltalk"),
           "rl": ("gsm8k", "tinygsm", "mbpp")}
FOLDERS = {"base": "base_checkpoints", "sft": "chatsft_checkpoints",
           "rl": "chatrl_checkpoints"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def official_result(tag, source, step=None):
    report = read_json(Path("results") / f"{tag}.json")
    expected = f"{source}:{tag}" + (f":{step}" if source in ("base", "sft") else "")
    assert report["model"] == expected, (tag, report["model"])
    assert report["suite"] == "data/val"
    assert report["config"] == OFFICIAL_CONFIG
    assert report["summary"]["num_problems"] == 638
    assert report["budget"]["within_budget"]
    return report


def costs():
    model = build_model({})
    base = stage_cost({"stage": "pretraining", "steps": 5040, "batch_size": 512}, model)[1]
    sft = stage_cost({"stage": "sft", "steps": 50, "batch_size": 512}, model)[1]
    math_plan = stage_cost({"stage": "rl", "math_tokens": 30_000_000}, model)[1]
    code_plan = stage_cost({"stage": "rl", "code_tokens": 5_000_000}, model)[1]
    old_sft = official_result("d12_exp69_sft50_sft", "sft", 50)
    old_math = official_result("d12_exp69_sft50_math_rl_30m", "rl")
    old_code = official_result("d12_exp69_sft50_code_rl_5m", "rl")
    assert math.isclose(old_sft["budget"]["pretrain_flops"], base, rel_tol=1e-9)
    assert math.isclose(old_sft["budget"]["sft_flops"], sft, rel_tol=1e-9)
    math_observed = old_math["budget"]["total_flops"] - old_sft["budget"]["total_flops"]
    code_observed = old_code["budget"]["total_flops"] - old_math["budget"]["total_flops"]
    assert math_observed > 0 and code_observed > 0
    conservative = (max(math_plan, math_observed), max(code_plan, code_observed))
    return base, sft, (math_plan, code_plan), conservative


def preflight():
    mix = read_json("configs/mixtures/exp20_code_heavy.json")
    assert mix["sources"] == {"finemath": .3, "codeparrot": .7}
    original_base = Path("runs/exp48_code_heavy_long.sh").read_text()
    original_sft = Path("runs/exp68_69_sft_duration_common.sh").read_text()
    original_wrapper = Path("runs/exp69_sft50.sh").read_text()
    for arg in ("--depth=12", "--aspect-ratio=64", "--head-dim=128", "--max-seq-len=1024",
                "--window-pattern=L", "--num-iterations=5040", "--batch-size=512",
                "--device-batch-size=32", "--mixture=\"$mixture\""):
        assert arg in original_base, f"Exp48 runner changed: {arg}"
    assert "sft_steps=50" in original_wrapper
    assert f'--mixture="{MIXTURE}"' in original_sft
    assert '--num-iterations="$sft_steps"' in original_sft
    assert '--math-tokens=30000000 --code-tokens=0' in original_sft
    assert '--math-tokens=0 --code-tokens=5000000' in original_sft
    for tag, source, step in (("d12_exp48_code_heavy_long_sft", "sft", 85),
                              ("d12_exp48_code_heavy_long_rl", "rl", None)):
        official_result(tag, source, step)
    base, sft, planned, conservative = costs()
    total = base + sft + sum(planned)
    observed = base + sft + sum(conservative)
    guarded = base + sft + 1.2 * sum(conservative)
    assert guarded < LIMIT
    print(f"Exp82 official plan {total:.16e}; observed-cost projection {observed:.16e}; "
          f"20% RL guard {guarded:.16e} FLOPs ({100 * guarded / LIMIT:.4f}%).", file=sys.stderr)
    return base, sft, planned, conservative


def checkpoint(root, source, tag, step=None):
    folder = root / FOLDERS[source] / tag
    if step is None:
        steps = [int(path.stem.removeprefix("model_")) for path in folder.glob("model_*.pt")]
        assert steps, f"No model checkpoint: {folder}"
        step = max(steps)
    model = folder / f"model_{step:06d}.pt"
    meta_path = folder / f"meta_{step:06d}.json"
    assert model.is_file() and meta_path.is_file(), f"Missing checkpoint pair: {source}:{tag}:{step}"
    meta = read_json(meta_path)
    assert meta.get("step", step) == step
    cfg = meta["model_config"]
    assert (cfg["n_layer"], cfg["n_embd"], cfg["sequence_len"],
            cfg["n_head"], cfg["window_pattern"]) == (12, 768, 1024, 6, "L")
    stages = meta["compute_ledger"]["stages"]
    assert math.isclose(sum(s["flops"] for s in stages),
                        meta["compute_ledger"]["train_flops"], rel_tol=1e-9)
    assert stages[-1]["model_tag"] == tag and stages[-1]["step"] == step
    return step, meta


def check_manifest_fingerprints(root, stages):
    for stage in stages:
        expected_kind = {"base_train": "pretrain", "sft": "sft", "rl": "rl"}[stage["stage"]]
        assert set(stage.get("data", {})) == {expected_kind}
        if expected_kind in ("pretrain", "sft"):
            assert set(stage["data"][expected_kind]) == set(SOURCES[expected_kind])
        for kind, sources in stage.get("data", {}).items():
            assert kind in SOURCES and set(sources).issubset(SOURCES[kind])
            for name, fingerprint in sources.items():
                folder = root / "data" / (name if kind == "pretrain" else f"{kind}/{name}")
                assert read_json(folder / "manifest.json")["fingerprint"] == fingerprint, (kind, name)


def reference(root):
    root = Path(root)
    preflight()
    metas = {}
    for source, tag, step in REFERENCE:
        actual, meta = checkpoint(root, source, tag, step)
        metas[tag] = meta
        if source != "base":
            report = official_result(tag, source, actual)
            assert math.isclose(meta["compute_ledger"]["train_flops"],
                                report["budget"]["total_flops"], rel_tol=1e-9)
        check_manifest_fingerprints(root, meta["compute_ledger"]["stages"])
    base, original_sft, exp69_sft, math_rl, code_rl = (metas[t] for _, t, _ in REFERENCE)
    base_stage = base["compute_ledger"]["stages"]
    assert len(base_stage) == 1 and base_stage[0]["stage"] == "base_train"
    assert base_stage[0].get("init_from") is None
    assert (base["user_config"]["depth"], base["user_config"]["aspect_ratio"],
            base["user_config"]["head_dim"], base["user_config"]["max_seq_len"],
            base["user_config"]["num_iterations"], base["batch_size"],
            base["device_batch_size"]) == (12, 64, 128, 1024, 5040, 512, 32)
    assert base["user_config"].get("init_seed", 42) == 42
    assert base["mixture"] == {"finemath": .3, "codeparrot": .7}
    assert (root / FOLDERS["base"] / REFERENCE[0][1] / "optim_005040_rank0.pt").is_file()
    assert len(original_sft["compute_ledger"]["stages"]) == 2
    assert original_sft["compute_ledger"]["stages"][-1]["parent"] == f"base:{REFERENCE[0][1]}:5040"
    original_user = original_sft["user_config"]
    assert (original_user["source"], original_user["model_tag"], original_user["model_step"],
            original_user["num_iterations"], original_user["batch_size"],
            original_user["device_batch_size"], original_user["mixture"],
            original_user["load_optimizer"]) == (
                "base", REFERENCE[0][1], 5040, -1, 512, 32, MIXTURE, 1)
    assert math.isclose(original_sft["compute_ledger"]["train_flops"],
                        official_result(REFERENCE[1][1], "sft", 85)["budget"]["total_flops"], rel_tol=1e-9)
    assert len(exp69_sft["compute_ledger"]["stages"]) == 2
    user = exp69_sft["user_config"]
    assert (user["source"], user["model_tag"], user["model_step"],
            user["num_iterations"], user["batch_size"], user["device_batch_size"],
            user["mixture"], user["load_optimizer"]) == (
                "base", REFERENCE[0][1], 5040, 50, 512, 32, MIXTURE, 1)
    assert exp69_sft["compute_ledger"]["stages"][-1]["parent"] == f"base:{REFERENCE[0][1]}:5040"
    for meta, parent, count in ((math_rl, f"sft:{REFERENCE[2][1]}:50", 3),
                                (code_rl, f"rl:{REFERENCE[3][1]}:757", 4)):
        stages = meta["compute_ledger"]["stages"]
        assert len(stages) == count and stages[-1]["stage"] == "rl"
        assert stages[-1]["parent"] == parent
    assert set(math_rl["compute_ledger"]["stages"][-1]["data"]["rl"]) == {"gsm8k"}
    assert set(code_rl["compute_ledger"]["stages"][-1]["data"]["rl"]) == {"tinygsm", "mbpp"}
    assert [meta["compute_ledger"]["stages"][0] for meta in
            (original_sft, exp69_sft, math_rl, code_rl)] == [base_stage[0]] * 4
    _exp48_rl_step, exp48_rl = checkpoint(root, "rl", "d12_exp48_code_heavy_long_rl")
    assert exp48_rl["compute_ledger"]["stages"][-1]["parent"] == \
        "sft:d12_exp48_code_heavy_long_sft:85"
    assert math.isclose(exp48_rl["compute_ledger"]["train_flops"],
                        official_result("d12_exp48_code_heavy_long_rl", "rl")["budget"]["total_flops"],
                        rel_tol=1e-9)
    check_manifest_fingerprints(root, exp48_rl["compute_ledger"]["stages"])
    tokenizer = root / "tokenizer" / "tokenizer.pkl"
    assert tokenizer.is_file() and (root / "tokenizer" / "token_bytes.pt").is_file()
    digest = hashlib.sha256()
    with tokenizer.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    assert digest.hexdigest() == read_json("results/exp34_sft_token_census.json")["tokenizer_sha256"]
    print("Verified Exp48/69 runner arguments, checkpoint metadata, official results, "
          "source fingerprints and tokenizer; historical initialization seed 42 is inferred from code.",
          file=sys.stderr)


def verify_stage(root, kind):
    root = Path(root)
    base_cost, sft_cost, _planned, conservative = preflight()
    index = {"base": 0, "sft": 1, "math": 2, "code": 3}[kind]
    source = ("base", "sft", "rl", "rl")[index]
    tag = TAGS[index]
    expected_step = (5040, 50, None, None)[index]
    step, meta = checkpoint(root, source, tag, expected_step)
    stages = meta["compute_ledger"]["stages"]
    assert len(stages) == index + 1
    assert [s["model_tag"] for s in stages] == list(TAGS[:index + 1])
    assert [s["stage"] for s in stages] == ["base_train", "sft"][:index + 1] + ["rl"] * max(0, index - 1)
    assert stages[-1].get("parent") == (None if index == 0 else
        f"{('base', 'sft', 'rl')[index - 1]}:{TAGS[index - 1]}:{stages[index - 1]['step']}")
    if index:
        _, parent = checkpoint(root, ("base", "sft", "rl")[index - 1],
                               TAGS[index - 1], stages[index - 1]["step"])
        assert stages[:-1] == parent["compute_ledger"]["stages"], "Inherited ledger changed"
    assert math.isclose(stages[0]["flops"], base_cost, rel_tol=1e-9)
    if index >= 1:
        assert math.isclose(stages[1]["flops"], sft_cost, rel_tol=1e-9)
    assert meta["compute_ledger"]["train_flops"] < LIMIT
    check_manifest_fingerprints(root, stages)
    if kind == "math":
        assert set(stages[-1]["data"]["rl"]) == {"gsm8k"}
    elif kind == "code":
        assert set(stages[-1]["data"]["rl"]) == {"tinygsm", "mbpp"}
    report = official_result(tag, source, step)
    budget = report["budget"]
    assert math.isclose(meta["compute_ledger"]["train_flops"], budget["total_flops"], rel_tol=1e-9)
    assert math.isclose(budget["pretrain_flops"], base_cost, rel_tol=1e-9)
    if index >= 1:
        assert math.isclose(budget["sft_flops"], sft_cost, rel_tol=1e-9)
    if kind == "base":
        user = meta["user_config"]
        assert user["init_seed"] == 123 and user["init_from"] is None
        assert (user["num_iterations"], user["batch_size"], user["device_batch_size"]) == (5040, 512, 32)
        packed = meta["dataloader_state_dict"]["packed_tokens"]
        assert sum(packed.values()) == 5040 * 512 * 1024
        print(f"Packed pretraining tokens {packed}; source epochs {meta['dataloader_state_dict']['sources']}",
              file=sys.stderr)
    if kind == "sft":
        user = meta["user_config"]
        assert user["require_optimizer_state"] == 1
        assert (user["source"], user["model_tag"], user["model_step"],
                user["num_iterations"], user["batch_size"], user["device_batch_size"],
                user["mixture"], user["load_optimizer"]) == (
                    "base", BASE, 5040, 50, 512, 32, MIXTURE, 1)
        assert (root / FOLDERS["sft"] / tag / "optim_000050_rank0.pt").is_file()
        audit = read_json(Path("results") / f"{SFT}.prefix_audit.json")
        assert audit["optimizer_updates"] == 50 and audit["target_slots"] == 50 * 512 * 1024
        assert audit == meta["sft_prefix_audit"] | {
            "model_tag": SFT, "parent": f"base:{BASE}:5040",
            "data_fingerprints": stages[1]["data"]["sft"], "rng_seed": 42}
        print(f"SFT source exposure {audit['source_examples']}; supervised targets {audit['source_supervised_tokens']}",
              file=sys.stderr)
    if kind in ("math", "code"):
        assert stages[-1]["math_tokens" if kind == "math" else "code_tokens"] >= (
            30_000_000 if kind == "math" else 5_000_000)
        print(f"RL realized tokens math={stages[-1]['math_tokens']:.0f}, "
              f"code={stages[-1]['code_tokens']:.0f}; updates={step}", file=sys.stderr)
    remaining = (sft_cost if index == 0 else 0) + 1.2 * sum(conservative[max(0, index - 1):])
    if index >= 2:
        remaining = 1.2 * sum(conservative[index - 1:])
    assert budget["total_flops"] + remaining < LIMIT
    print(f"Verified {source}:{tag}:{step}, cumulative {budget['total_flops']:.16e}, "
          f"future with RL margin {remaining:.16e}", file=sys.stderr)
    return step


def continuation(root, results_dir="results"):
    """Verify the completed base and reserve its original, unused descendants."""
    from scripts.exp81_control import prepared_jsonl_hash, sha256_file

    root = Path(root)
    reference(root)
    assert verify_stage(root, "base") == 5040
    _, base = checkpoint(root, "base", BASE, 5040)
    _, original = checkpoint(root, "base", REFERENCE[0][1], 5040)
    assert base["model_config"] == original["model_config"]
    assert base["mixture"] == original["mixture"] == {"finemath": .3, "codeparrot": .7}
    assert base["compute_ledger"]["stages"][0]["data"] == original["compute_ledger"]["stages"][0]["data"]
    # Output names, initialization, and passive source accounting are the only differences.
    for key, value in original["user_config"].items():
        if key not in {"model_tag", "init_seed", "log_packed_source_tokens"}:
            assert base["user_config"][key] == value, f"Pretraining setting differs: {key}"
    assert base["user_config"].get("resume_from_step", -1) == -1
    optimizer = root / FOLDERS["base"] / BASE / "optim_005040_rank0.pt"
    assert optimizer.is_file() and optimizer.stat().st_size > 0, "Missing completed base optimizer"
    for source, tag in (("sft", SFT), ("rl", MATH), ("rl", CODE)):
        assert not (root / FOLDERS[source] / tag).exists(), f"Partial/existing checkpoint target: {tag}"
        for suffix in (".json", ".prefix_audit.json", ".gpu_memory_mib.txt"):
            assert not (Path(results_dir) / f"{tag}{suffix}").exists(), f"Partial/existing output: {tag}{suffix}"
    packed = base["dataloader_state_dict"]["packed_tokens"]
    original_loader = original.get("dataloader_state_dict", {})
    previous = original_loader.get("packed_tokens")
    print(f"Exp82 packed exposure {packed}; shares "
          f"{ {k: v / sum(packed.values()) for k, v in packed.items()} }; "
          f"Exp48 packed counters: {previous if previous is not None else 'not recorded'}. "
          "Nominal weights balance pre-crop buffer intake, not packed input tokens.", file=sys.stderr)
    data_hashes = {f"{kind}/{name}": prepared_jsonl_hash(root, kind, name)
                   for kind in ("sft", "rl") for name in SOURCES[kind]}
    files = {"model": root / FOLDERS["base"] / BASE / "model_005040.pt",
             "metadata": root / FOLDERS["base"] / BASE / "meta_005040.json",
             "optimizer": optimizer, "tokenizer": root / "tokenizer/tokenizer.pkl"}
    return {"parent": f"base:{BASE}:5040", "init_seed": base["user_config"]["init_seed"],
            "train_flops": base["compute_ledger"]["train_flops"],
            "file_sha256": {name: sha256_file(path) for name, path in files.items()},
            "training_jsonl_sha256": data_hashes, "packed_input_tokens": packed,
            "exp48_packed_input_tokens": previous,
            "source_intake_tokens": base["dataloader_state_dict"].get("tokens"),
            "exp48_source_intake_tokens": original_loader.get("tokens"),
            "source_positions": base["dataloader_state_dict"]["sources"],
            "exp48_source_positions": original_loader.get("sources"),
            "exact_historical_packed_equality_verified": previous == packed if previous is not None else False,
            "descendant_outputs_absent": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "reference", "stage", "continuation"))
    parser.add_argument("--base-dir", type=Path)
    parser.add_argument("--kind", choices=("base", "sft", "math", "code"))
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()
    if args.mode == "preflight":
        preflight()
    elif args.mode == "reference":
        assert args.base_dir is not None
        reference(args.base_dir)
    elif args.mode == "continuation":
        assert args.base_dir is not None and args.audit_output is not None
        assert not args.audit_output.exists(), f"Audit already exists: {args.audit_output}"
        with redirect_stdout(sys.stderr):
            audit = continuation(args.base_dir)
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        with args.audit_output.open("x", encoding="utf-8") as stream:
            json.dump(audit, stream, indent=2)
            stream.write("\n")
    else:
        assert args.base_dir is not None and args.kind is not None
        # stdout is a machine-readable interface used by shell command substitution.
        # Redirect nested diagnostics too, so future helpers cannot contaminate it.
        with redirect_stdout(sys.stderr):
            step = verify_stage(args.base_dir, args.kind)
        print(step)


if __name__ == "__main__":
    main()
