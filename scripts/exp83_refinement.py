"""Preflight and post-stage ledger checks for the two Exp83 SFT composition arms."""

import argparse
import json
import math
from pathlib import Path

from nanochat.sft_token_sampler import SOURCES, rows_sha256
from scripts.exp34_sft_dry_run import sha256_file
from scripts.exp82_replication import BASE, SFT, MATH, CODE, checkpoint, official_result, verify_stage
from scripts.plan_budget import build_model, stage_cost


TAGS = {
    "Exp83Control": ("d12_exp83_control_sft50", "d12_exp83_control_math_rl_30m", "d12_exp83_control_code_rl_5m"),
    "Exp83Treatment": ("d12_exp83_treatment_sft50", "d12_exp83_treatment_math_rl_30m", "d12_exp83_treatment_code_rl_5m"),
}
BASE_COST = 2.0448349745106125e18
SFT_COST = 2.02860612550656e16


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def plan_check(root, path):
    root = Path(root)
    plan = read(path)
    if plan["status"] != "feasible" or set(plan["candidates"]) != set(TAGS):
        raise ValueError("Exp83 requires both feasible packed inventories")
    audit_path = Path("results/d12_exp82_seed123_sft50.prefix_audit.json")
    if plan["reference_audit_sha256"] != sha256_file(audit_path):
        raise ValueError("Exp82 reference audit changed since CPU feasibility")
    if plan["census_sha256"] != sha256_file("results/exp34_sft_token_census.json"):
        raise ValueError("Exp34 census changed since CPU feasibility")
    if plan["tokenizer_sha256"] != sha256_file(root / "tokenizer/tokenizer.pkl"):
        raise ValueError("Tokenizer changed since CPU feasibility")
    for source in SOURCES:
        folder = root / "data/sft" / source
        manifest = read(folder / "manifest.json")
        if manifest["fingerprint"] != plan["manifests"][source]["fingerprint"]:
            raise ValueError(f"SFT {source} manifest changed")
        if sha256_file(folder / "train.jsonl") != plan["train_jsonl_sha256"][source]:
            raise ValueError(f"SFT {source} training bytes changed")
    for name, packed in plan["candidates"].items():
        if (packed["status"] != "feasible" or packed["steps"] != 50 or
                packed["training_target_slots"] != 26_214_400 or len(packed["rows"]) != 25_600 or
                packed["rows_sha256"] != rows_sha256(packed["rows"]) or
                packed["exposure"]["mbpp"]["max_exposure"] > 12):
            raise ValueError(f"Invalid {name} packed inventory")
    return plan


def preflight(root, plan_path, candidate):
    root = Path(root)
    plan = plan_check(root, plan_path)
    # Verify all four completed Exp82 stages, official greedy results and ledger.
    for kind in ("base", "sft", "math", "code"):
        verify_stage(root, kind)
    for source, tag, step, reported in (("base", BASE, 5040, 1.2704),
                                        ("sft", SFT, 50, 13.9785),
                                        ("rl", MATH, None, 33.1110),
                                        ("rl", CODE, None, 36.8800)):
        result = official_result(tag, source, step)
        if not math.isclose(100 * result["summary"]["final_score"], reported, abs_tol=0.0001):
            raise ValueError(f"Exp82 {tag} official score differs from the reported outcome")
    if not math.isclose(100 * official_result(CODE, "rl")["budget"]["fraction_of_budget"],
                        70.0794, abs_tol=0.0001):
        raise ValueError("Exp82 final budget differs from the reported outcome")
    base_step, base = checkpoint(root, "base", BASE, 5040)
    if base_step != 5040 or not math.isclose(base["compute_ledger"]["train_flops"], BASE_COST, rel_tol=1e-9):
        raise ValueError("Unexpected Exp82 parent cost")
    optimizer = root / "base_checkpoints" / BASE / "optim_005040_rank0.pt"
    if not optimizer.is_file() or optimizer.stat().st_size == 0:
        raise ValueError("Missing Exp82 parent optimizer state")
    for tag, folder in zip(TAGS[candidate], ("chatsft_checkpoints", "chatrl_checkpoints", "chatrl_checkpoints")):
        if (root / folder / tag).exists():
            raise FileExistsError(f"Existing Exp83 checkpoint: {tag}")
        if (Path("results") / f"{tag}.json").exists():
            raise FileExistsError(f"Existing Exp83 result: {tag}")
    model = build_model({})
    if not math.isclose(stage_cost({"stage": "sft", "steps": 50, "batch_size": 512}, model)[1], SFT_COST, rel_tol=1e-9):
        raise ValueError("SFT planner changed")
    rl_plan = sum(stage_cost({"stage": "rl", "math_tokens": m, "code_tokens": c}, model)[1]
                  for m, c in ((30_000_000, 0), (0, 5_000_000)))
    if BASE_COST + SFT_COST + 1.2 * rl_plan >= 3e18:
        raise ValueError("Exp83 guarded lineage exceeds budget")
    return plan


def stage_check(root, plan_path, candidate, kind):
    root = Path(root)
    plan = plan_check(root, plan_path)
    tags = TAGS[candidate]
    index = {"sft": 0, "math": 1, "code": 2}[kind]
    source = "sft" if index == 0 else "rl"
    step, meta = checkpoint(root, source, tags[index], 50 if index == 0 else None)
    result = official_result(tags[index], source, step)
    stages = meta["compute_ledger"]["stages"]
    expected_parent = f"base:{BASE}:5040" if index == 0 else f"{('sft', 'rl')[index - 1]}:{tags[index - 1]}:{stages[index - 1]['step']}"
    if len(stages) != index + 2 or stages[-1]["parent"] != expected_parent:
        raise ValueError("Exp83 stage ancestry changed")
    if index == 0:
        user = meta["user_config"]
        if (not user.get("require_optimizer_state") or not user.get("load_optimizer") or
                (user.get("source"), user.get("model_tag"), user.get("model_step"),
                 user.get("num_iterations"), user.get("batch_size"), user.get("device_batch_size"),
                 meta.get("max_seq_len"), user.get("init_lr_frac"), user.get("warmup_ratio"),
                 user.get("warmdown_ratio"), user.get("final_lr_frac")) !=
                ("base", BASE, 5040, 50, 512, 32, 1024, 0.8, 0.0, 0.5, 0.0) or
                stages[1]["token_balanced"]["rows_sha256"] != plan["candidates"][candidate]["rows_sha256"]):
            raise ValueError("Exp83 SFT did not use the planned inventory and inherited optimizer")
        optimizer = root / "chatsft_checkpoints" / tags[0] / "optim_000050_rank0.pt"
        if not optimizer.is_file() or optimizer.stat().st_size == 0:
            raise ValueError("Missing Exp83 SFT optimizer checkpoint")
    else:
        previous_source = "sft" if index == 1 else "rl"
        _, previous = checkpoint(root, previous_source, tags[index - 1], stages[index - 1]["step"])
        if stages[:-1] != previous["compute_ledger"]["stages"]:
            raise ValueError("Exp83 inherited ledger changed")
        if set(stages[-1]["data"]["rl"]) != ({"gsm8k"} if index == 1 else {"tinygsm", "mbpp"}):
            raise ValueError("Exp83 fixed RL problem sources changed")
    if not math.isclose(meta["compute_ledger"]["train_flops"], result["budget"]["total_flops"], rel_tol=1e-9):
        raise ValueError("Exp83 result and checkpoint FLOP ledgers differ")
    return step, result["summary"]["final_score"], result["budget"]["fraction_of_budget"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "stage"))
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--plan", default="results/exp83_sft_feasibility.json")
    parser.add_argument("--candidate", required=True, choices=tuple(TAGS))
    parser.add_argument("--kind", choices=("sft", "math", "code"))
    args = parser.parse_args()
    if args.mode == "preflight":
        plan = preflight(args.base_dir, args.plan, args.candidate)
        chosen = plan["candidates"][args.candidate]
        print(f"Exp83 {args.candidate} ready: actual supervised shares {chosen['actual_supervised_shares']}; "
              f"supervised targets {chosen['supervised_target_tokens']}; padding {chosen['padding_target_tokens']}; "
              f"MBPP maximum exposure {chosen['exposure']['mbpp']['max_exposure']}")
    else:
        if not args.kind:
            parser.error("--kind is required for stage verification")
        print("Exp83 verified", args.candidate, args.kind, stage_check(args.base_dir, args.plan, args.candidate, args.kind))


if __name__ == "__main__":
    main()
