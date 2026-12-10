"""Exp85 recipe replay on Exp48: exact planned SFT tensors, qualified seed comparison."""
import argparse
from contextlib import redirect_stdout
import json
import math
import os
from pathlib import Path
import sys
import time

from nanochat.sft_prefix_audit import PrefixAudit
from nanochat.sft_token_sampler import render_plan_batch, plan_batch_examples
from nanochat.tokenizer import get_tokenizer
from scripts.sft_token_census import load_training_sources
from scripts.exp81_control import sha256_file, prepared_jsonl_hash
from scripts.exp82_replication import checkpoint, official_result, check_manifest_fingerprints, BASE as SEED123_BASE
from scripts.exp83_refinement import plan_check, stage_check, TAGS as REFERENCE_TAGS
from scripts.exp84_85_code_horizon import PARENT as MATH_REFERENCE
from scripts.exp86_87_math_refinement import validate_child, validate_report
from scripts.plan_budget import build_model, stage_cost

BASE = "d12_exp48_code_heavy_long_base"
TAGS = ("d12_exp89_exp48_control_sft50", "d12_exp89_exp48_math_rl_30m", "d12_exp89_exp48_code_rl_7p5m")
REFERENCE_CODE = "d12_exp85_exp83control_code_rl_7p5m"
PLAN = "results/exp83_sft_feasibility.json"
AUDIT = Path("results/exp89.startup.json")
PREFIX_FIELDS = ("xy_prefix_sha256", "consumed_microbatches", "target_slots", "supervised_targets",
                 "source_examples", "source_supervised_tokens", "sample_multiplicities_sha256")


def read(path):
    return json.loads(Path(path).read_text())


def replay_prefix(plan, tasks, tokenizer):
    """Reconstruct reference from its saved inventory; never claim historical capture."""
    audit = PrefixAudit(plan["steps"], plan["steps"], plan["batch_size"] // plan["device_batch_size"])
    audit.initial_lrs = []  # only data hashes are returned; no fictitious LR evidence
    for micro in range(plan["steps"] * audit.grad_accum_steps):
        x, y = render_plan_batch(plan, tasks, tokenizer, micro)
        audit.enqueue(plan_batch_examples(plan, tasks, tokenizer, micro))
        audit.consume(x, y)
        if (micro + 1) % audit.grad_accum_steps == 0:
            step = (micro + 1) // audit.grad_accum_steps
            audit.record_applied_lr(step, 0, 0, [], 0)
            audit.finish_step(step)
    summary = audit.summary()
    return {k: summary[k] for k in PREFIX_FIELDS} | {
        "update_xy_sha256": [s["xy_sha256"] for s in summary["steps"]],
        "optimizer_updates": summary["optimizer_updates"], "evidence": "reconstructed validated Exp83Control inventory"}


def compare_prefix(expected, actual):
    if any(actual[k] != expected[k] for k in PREFIX_FIELDS) or actual["optimizer_updates"] != 50 or \
            [s["xy_sha256"] for s in actual["steps"]] != expected["update_xy_sha256"] or actual["last_applied_lr_multiplier"] != 0:
        raise ValueError("Consumed Exp89 inputs/loss masks or optimizer-update counts differ from reference replay")


def budget():
    model = build_model({})
    base = stage_cost({"stage": "pretraining", "steps": 5040, "batch_size": 512}, model)[1]
    sft = stage_cost({"stage": "sft", "steps": 50, "batch_size": 512}, model)[1]
    math_rl = stage_cost({"stage": "rl", "math_tokens": 30_000_000}, model)[1]
    code = stage_cost({"stage": "rl", "code_tokens": 7_500_000}, model)[1]
    guard = base + sft + 1.2 * (math_rl + code)
    if guard >= 3e18:
        raise ValueError("Exp89 guarded lineage exceeds budget")
    return {"inherited_base": base, "new_sft": sft, "new_math_rl": math_rl, "new_code_rl": code,
            "incremental_exploration": sft + math_rl + code, "projected_total": base + sft + math_rl + code,
            "guarded_total": guard}


def unused(root):
    paths = [AUDIT, Path("results/exp89.sft_prefix.json")]
    for i, tag in enumerate(TAGS):
        paths.append(Path(root) / ("chatsft_checkpoints" if i == 0 else "chatrl_checkpoints") / tag)
        paths.extend(Path("results") / f"{tag}{suffix}" for suffix in (".json", ".training.log"))
    for path in paths:
        if path.exists():
            raise FileExistsError(f"Existing Exp89 output: {path}")


def base_compatibility(original, seed123):
    if original["model_config"] != seed123["model_config"] or original["mixture"] != seed123["mixture"] or original["mixture"] != {"finemath": .3, "codeparrot": .7}:
        raise ValueError("Pretrained architecture or nominal source recipe differs")
    a, b = original["compute_ledger"]["stages"], seed123["compute_ledger"]["stages"]
    if len(a) != 1 or len(b) != 1 or a[0]["stage"] != "base_train" or a[0].get("init_from") is not None or a[0]["data"] != b[0]["data"]:
        raise ValueError("Incorrect base ancestry or pretraining fingerprints")
    for key, value in original["user_config"].items():
        if key not in {"model_tag", "init_seed", "log_packed_source_tokens"} and seed123["user_config"].get(key) != value:
            raise ValueError(f"Nominal pretraining setting differs: {key}")
    if original["user_config"].get("init_seed", 42) != 42 or seed123["user_config"].get("init_seed") != 123:
        raise ValueError("Unexpected initialization labels")
    if not math.isclose(original["compute_ledger"]["train_flops"], budget()["inherited_base"], rel_tol=1e-12):
        raise ValueError("Exp48 base compute differs from the recipe")


def references(root):
    root = Path(root)
    plan_doc = plan_check(root, PLAN)
    for kind in ("sft", "math", "code"):
        stage_check(root, PLAN, "Exp83Control", kind)
    _, original = checkpoint(root, "base", BASE, 5040)
    _, seed123 = checkpoint(root, "base", SEED123_BASE, 5040)
    base_compatibility(original, seed123)
    for meta in (original, seed123):
        check_manifest_fingerprints(root, meta["compute_ledger"]["stages"])
    _, math_meta = checkpoint(root, "rl", MATH_REFERENCE, 772)
    ref_step, ref_code = checkpoint(root, "rl", REFERENCE_CODE)
    validate_child(ref_code, math_meta, f"rl:{MATH_REFERENCE}:772", "code", 7_500_000)
    check_manifest_fingerprints(root, ref_code["compute_ledger"]["stages"])
    result = official_result(REFERENCE_CODE, "rl")
    validate_report(result, ref_code["compute_ledger"]["train_flops"])
    if not math.isclose(100 * result["summary"]["final_score"], 38.8655, abs_tol=.000051) or not math.isclose(100 * result["budget"]["fraction_of_budget"], 70.1660, abs_tol=.000051):
        raise ValueError("Exp85 official outcome differs from reported recipe reference")
    return plan_doc, original, seed123, ref_step, ref_code


def preflight(root):
    started = time.time()
    root = Path(root)
    unused(root)
    plan_doc, original, seed123, ref_step, ref_code = references(root)
    folder = root / "base_checkpoints" / BASE
    files = {"model": folder / "model_005040.pt", "metadata": folder / "meta_005040.json",
             "optimizer": folder / "optim_005040_rank0.pt", "tokenizer": root / "tokenizer/tokenizer.pkl"}
    if any(not p.is_file() or not p.stat().st_size for p in files.values()):
        raise ValueError("Missing Exp48 model, optimizer, metadata or fixed tokenizer")
    data_hashes = {f"{kind}/{name}": prepared_jsonl_hash(root, kind, name)
                   for kind, names in (("sft", ("gsm8k", "mbpp", "tinygsm", "smoltalk")), ("rl", ("gsm8k", "mbpp", "tinygsm"))) for name in names}
    tasks, _ = load_training_sources(root)
    try:
        expected = replay_prefix(plan_doc["candidates"]["Exp83Control"], tasks, get_tokenizer())
    finally:
        for task in tasks.values():
            if task._file is not None:
                task._file.close()
    if expected["supervised_targets"] != plan_doc["candidates"]["Exp83Control"]["supervised_target_tokens"]:
        raise ValueError("Reconstructed reference supervision differs from saved inventory")
    _, reference_sft = checkpoint(root, "sft", REFERENCE_TAGS["Exp83Control"][0], 50)
    captured = reference_sft.get("sft_prefix_audit")
    if captured is not None:
        compare_prefix(expected, captured)
    costs = budget()
    observed_rl = sum(s["flops"] for s in ref_code["compute_ledger"]["stages"] if s["stage"] == "rl")
    costs["guarded_total"] = costs["inherited_base"] + costs["new_sft"] + 1.2 * max(observed_rl, costs["new_math_rl"] + costs["new_code_rl"])
    if costs["guarded_total"] >= 3e18:
        raise ValueError("Observed-reference guarded lineage exceeds budget")
    return {"parent": f"base:{BASE}:5040", "parent_ledger": original["compute_ledger"],
            "file_sha256": {k: sha256_file(v) for k, v in files.items()}, "training_jsonl_sha256": data_hashes,
            "plan_sha256": sha256_file(PLAN), "expected_prefix": expected,
            "reference_consumed_prefix_captured": captured is not None,
            "reference_code_step": ref_step, "reference_code_ledger": ref_code["compute_ledger"],
            "historical_pretrain_packed_equality_verified": False,
            "exp48_packed_tokens": original.get("dataloader_state_dict", {}).get("packed_tokens"),
            "exp82_packed_tokens": seed123.get("dataloader_state_dict", {}).get("packed_tokens"),
            "costs": costs, "started_unix": started}


def verify_stage(root, kind):
    root = Path(root)
    audit = read(AUDIT)
    if sha256_file(PLAN) != audit["plan_sha256"]:
        raise ValueError("Exp83 inventory changed since startup")
    i = {"sft": 0, "math": 1, "code": 2}[kind]
    # Verify every predecessor too; a final endpoint cannot bypass the SFT audit.
    if i:
        parent_step = verify_stage(root, ("sft", "math")[i - 1])
        parent_source, parent_tag = ("sft" if i == 1 else "rl"), TAGS[i - 1]
    else:
        parent_source, parent_tag, parent_step = "base", BASE, 5040
    _, parent = checkpoint(root, parent_source, parent_tag, parent_step)
    source = "sft" if i == 0 else "rl"
    step, meta = checkpoint(root, source, TAGS[i], 50 if i == 0 else None)
    ledger = meta["compute_ledger"]
    if i == 0:
        if (parent["compute_ledger"] != audit["parent_ledger"] or
                meta["model_config"] != parent["model_config"] or
                ledger["stages"][:-1] != parent["compute_ledger"]["stages"] or
                ledger["stages"][-1]["parent"] != audit["parent"] or ledger["stages"][-1]["stage"] != "sft" or
                not math.isclose(ledger["stages"][-1]["flops"], budget()["new_sft"], rel_tol=1e-12)):
            raise ValueError("Exp89 SFT ancestry or FLOPs differ")
        uids = [s.get("uid") for s in ledger["stages"]]
        if any(not u for u in uids) or len(uids) != len(set(uids)):
            raise ValueError("Missing or reused Exp89 SFT stage UID")
        user = meta["user_config"]
        if not user.get("load_optimizer") or not user.get("require_optimizer_state") or not user.get("replicate_exp83_control"):
            raise ValueError("Exp89 did not require its saved optimizer and designated replay")
        _, reference_sft = checkpoint(root, "sft", REFERENCE_TAGS["Exp83Control"][0], 50)
        for key in ("num_iterations", "batch_size", "device_batch_size", "init_lr_frac", "warmup_ratio", "warmdown_ratio", "final_lr_frac", "mixture", "token_balanced_candidate"):
            if user.get(key) != reference_sft["user_config"].get(key):
                raise ValueError(f"SFT recipe differs from Control: {key}")
        if meta["token_balanced"] != reference_sft["token_balanced"]:
            raise ValueError("Exp89 did not use the exact Exp83Control inventory")
        actual = read("results/exp89.sft_prefix.json")
        compare_prefix(audit["expected_prefix"], actual)
        if meta["sft_prefix_audit"]["xy_prefix_sha256"] != actual["xy_prefix_sha256"]:
            raise ValueError("Saved SFT metadata and consumed-prefix audit differ")
    else:
        validate_child(meta, parent, f"{parent_source}:{parent_tag}:{parent_step}", "math" if i == 1 else "code", 30_000_000 if i == 1 else 7_500_000)
        if set(ledger["stages"][-1]["data"]["rl"]) != ({"gsm8k"} if i == 1 else {"tinygsm", "mbpp"}):
            raise ValueError("Exp89 fixed RL source set differs")
    check_manifest_fingerprints(root, ledger["stages"])
    result = official_result(TAGS[i], source, step)
    validate_report(result, ledger["train_flops"])
    remaining = (budget()["new_math_rl"] + budget()["new_code_rl"] if i == 0 else budget()["new_code_rl"] if i == 1 else 0)
    if ledger["train_flops"] + 1.2 * remaining >= 3e18:
        raise ValueError("Exp89 remaining lineage budget exceeded")
    print(f"Verified Exp89 {kind}:{step}; score {100 * result['summary']['final_score']:.4f}; cumulative {ledger['train_flops']:.16e}", file=sys.stderr)
    return step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("budget", "preflight", "start", "stage"))
    parser.add_argument("--base-dir", type=Path)
    parser.add_argument("--kind", choices=("sft", "math", "code"))
    args = parser.parse_args()
    if args.mode == "budget":
        print(json.dumps(budget(), indent=2)); return
    if args.base_dir is None:
        parser.error("--base-dir required")
    os.environ["NANOCHAT_BASE_DIR"] = str(args.base_dir.resolve())
    if args.mode in ("preflight", "start"):
        with redirect_stdout(sys.stderr):
            audit = preflight(args.base_dir)
        if args.mode == "start":
            with AUDIT.open("x") as stream:
                json.dump(audit, stream, indent=2)
        print(json.dumps(audit["costs"], indent=2))
    else:
        if not args.kind:
            parser.error("--kind required")
        with redirect_stdout(sys.stderr):
            step = verify_stage(args.base_dir, args.kind)
        print(step)


if __name__ == "__main__":
    main()
