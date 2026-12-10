"""Guard, cost and summarize two independent code-RL horizons from Exp83 Control."""

import argparse
import json
import math
import re
import time
from pathlib import Path

from scripts.exp82_replication import checkpoint, official_result, check_manifest_fingerprints
from scripts.exp83_refinement import stage_check, TAGS
from scripts.exp81_control import prepared_jsonl_hash, sha256_file
from scripts.plan_budget import build_model, stage_cost

PARENT = "d12_exp83_control_math_rl_30m"
PARENT_STEP = 772
PARENT_COST = 2.097012637721848e18
PARENT_UID = "e008776ec51641e3b4d99f3ac1513ca2"
EXPERIMENTS = {
    "84": ("d12_exp84_exp83control_code_rl_2p5m", 2_500_000),
    "85": ("d12_exp85_exp83control_code_rl_7p5m", 7_500_000),
}
EXPECTED = {"Exp83Control": (17.7038, 37.5268, 38.7594),
            "Exp83Treatment": (20.1849, 36.3726, 34.9424)}
EXPECTED_BUDGETS = {"Exp83Control": (68.8374, 69.9004, 70.0781),
                    "Exp83Treatment": (68.8374, 69.9066, 70.0825)}
SUBSETS = {"math/arithmetic": 200, "math/gsm8k_easy": 147,
           "code/python_math": 200, "code/mbpp_easy": 91}


def verify_results():
    reports = {}
    for arm, tags in TAGS.items():
        for i, tag in enumerate(tags):
            report = official_result(tag, "sft" if i == 0 else "rl", 50 if i == 0 else None)
            summary, budget = report["summary"], report["budget"]
            if set(summary["subsets"]) != set(SUBSETS):
                raise ValueError(f"Wrong official subsets: {tag}")
            for name, count in SUBSETS.items():
                item = summary["subsets"][name]
                if item["n"] != count or not 0 <= item["accuracy"] <= 1:
                    raise ValueError(f"Invalid subset: {tag}:{name}")
            score = sum(item["accuracy"] for item in summary["subsets"].values()) / 4
            if not math.isclose(score, summary["final_score"], abs_tol=1e-12):
                raise ValueError(f"Score arithmetic mismatch: {tag}")
            if not math.isclose(100 * score, EXPECTED[arm][i], abs_tol=.000051):
                raise ValueError(f"Unexpected Exp83 score: {tag}")
            if not math.isclose(sum(budget[k] for k in ("pretrain_flops", "sft_flops", "rl_flops")),
                                budget["total_flops"], rel_tol=1e-12):
                raise ValueError(f"Budget arithmetic mismatch: {tag}")
            if not 0 < budget["total_flops"] < 3e18 or not math.isclose(
                    budget["fraction_of_budget"], budget["total_flops"] / 3e18, rel_tol=1e-12):
                raise ValueError(f"Invalid budget fraction: {tag}")
            if not math.isclose(100 * budget["fraction_of_budget"], EXPECTED_BUDGETS[arm][i], abs_tol=.000051):
                raise ValueError(f"Unexpected budget: {tag}")
            reports[tag] = report
    return reports


def costs(experiment):
    _, tokens = EXPERIMENTS[experiment]
    planned = stage_cost({"stage": "rl", "code_tokens": tokens}, build_model({}))[1]
    # Use actual Exp83 Control code cost where available; planner always works locally.
    ref = Path("results/d12_exp83_control_code_rl_5m.json")
    observed = None
    if ref.exists():
        observed = (official_result(TAGS["Exp83Control"][2], "rl")["budget"]["total_flops"] - PARENT_COST) * tokens / 5e6
        if observed <= 0:
            raise ValueError("Nonpositive reference code-RL cost")
    guard = 1.2 * max(planned, observed or 0)
    if PARENT_COST + guard >= 3e18:
        raise ValueError("Guarded lineage exceeds budget")
    return {"code_target": tokens, "parent_flops": PARENT_COST, "planned_increment": planned,
            "observed_scaled_increment": observed, "projected_total": PARENT_COST + planned,
            "guarded_total": PARENT_COST + guard}


def output_paths(root, experiment):
    tag, _ = EXPERIMENTS[experiment]
    return (Path(root) / "chatrl_checkpoints" / tag,
            *(Path("results") / f"{tag}{suffix}" for suffix in
              (".json", ".training.log", ".startup.json", ".metrics.json")))


def preflight(root, experiment):
    started = time.time()
    root = Path(root)
    for path in output_paths(root, experiment):
        if path.exists():
            raise FileExistsError(f"Refusing existing output: {path}")
    verify_results()
    for kind in ("sft", "math", "code"):
        stage_check(root, "results/exp83_sft_feasibility.json", "Exp83Control", kind)
    step, meta = checkpoint(root, "rl", PARENT, PARENT_STEP)
    ledger = meta["compute_ledger"]
    if step != 772 or len(ledger["stages"]) != 3 or ledger["stages"][-1].get("uid") != PARENT_UID or not math.isclose(
            ledger["train_flops"], PARENT_COST, rel_tol=1e-13):
        raise ValueError("Unexpected Exp83 Control parent compute or ancestry")
    uids = [s.get("uid") for s in ledger["stages"]]
    if any(not u for u in uids) or len(set(uids)) != len(uids):
        raise ValueError("Missing or duplicate parent stage UIDs")
    check_manifest_fingerprints(root, ledger["stages"])
    data = {s: prepared_jsonl_hash(root, "rl", s) for s in ("tinygsm", "mbpp")}
    reference = checkpoint(root, "rl", TAGS["Exp83Control"][2])[1]
    check_manifest_fingerprints(root, reference["compute_ledger"]["stages"])
    parent_dir = root / "chatrl_checkpoints" / PARENT
    files = {"model": parent_dir / "model_000772.pt", "metadata": parent_dir / "meta_000772.json",
             "tokenizer": root / "tokenizer/tokenizer.pkl"}
    if any(not p.is_file() or not p.stat().st_size for p in files.values()):
        raise ValueError("Missing or empty parent/tokenizer file")
    return {"parent": f"rl:{PARENT}:772", "parent_ledger": ledger,
            "file_sha256": {k: sha256_file(p) for k, p in files.items()},
            "training_jsonl_sha256": data, "costs": costs(experiment),
            "code_reference_data": reference["compute_ledger"]["stages"][-1]["data"],
            "started_unix": started}


def summarize(root, experiment):
    tag, tokens = EXPERIMENTS[experiment]
    _, result_path, log_path, startup_path, metrics_path = output_paths(root, experiment)
    if metrics_path.exists():
        raise FileExistsError(metrics_path)
    startup = json.loads(startup_path.read_text())
    step, meta = checkpoint(Path(root), "rl", tag)
    _, parent = checkpoint(Path(root), "rl", PARENT, 772)
    ledger, last = meta["compute_ledger"], meta["compute_ledger"]["stages"][-1]
    if (parent["compute_ledger"] != startup["parent_ledger"] or
            meta["model_config"] != parent["model_config"] or
            ledger["stages"][:-1] != startup["parent_ledger"]["stages"] or
            last.get("parent") != f"rl:{PARENT}:772" or last["stage"] != "rl" or
            not last.get("uid") or last["uid"] in {s["uid"] for s in ledger["stages"][:-1]} or
            last["data"] != startup["code_reference_data"] or
            last["math_tokens"] != 0 or last["code_tokens"] < tokens or
            not math.isclose(ledger["train_flops"], PARENT_COST + last["flops"], rel_tol=1e-12) or
            not 0 < ledger["train_flops"] < 3e18):
        raise ValueError("Incorrect final ancestry, domain, token target or FLOP ledger")
    report = official_result(tag, "rl")
    if not math.isclose(report["budget"]["total_flops"], ledger["train_flops"], rel_tol=1e-12):
        raise ValueError("Final official result/ledger mismatch")
    records = [{"step": int(a), "reward_rounded": float(b), "elapsed_seconds_rounded": int(c)}
               for a, b, c in re.findall(r"Step (\d+) \| code \| mean reward ([\d.]+).*?tokens \| (\d+)s", log_path.read_text())]
    if [r["step"] for r in records] != list(range(1, step + 1)):
        raise ValueError("Missing/noncontiguous reward log records")
    refs = verify_results()
    comparison = {name: {"score": r["summary"]["final_score"],
                          "accuracies": {k: v["accuracy"] for k, v in r["summary"]["subsets"].items()}}
                  for name, r in {"0M": refs[PARENT], "5M": refs[TAGS["Exp83Control"][2]],
                                  tag: report}.items()}
    metrics = {"target_code_tokens": tokens, "realized_code_tokens": last["code_tokens"],
               "optimizer_updates": step, "new_rl_flops": last["flops"],
               "cumulative_flops": ledger["train_flops"], "training_reward_updates": records,
               "training_seconds_through_last_update_rounded": records[-1]["elapsed_seconds_rounded"],
               "wall_seconds_including_preflight_and_evaluation": time.time() - startup["started_unix"],
               "comparison": comparison}
    with metrics_path.open("x") as stream:
        json.dump(metrics, stream, indent=2)
    print(json.dumps(metrics | {"training_reward_updates": f"{len(records)} records saved"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("results", "budget", "preflight", "start", "finish"))
    parser.add_argument("--experiment", choices=tuple(EXPERIMENTS), default="84")
    parser.add_argument("--base-dir", type=Path)
    args = parser.parse_args()
    if args.mode == "results":
        for tag, r in verify_results().items():
            print(tag, json.dumps(r["summary"]), json.dumps(r["budget"]))
    elif args.mode == "budget":
        print(json.dumps(costs(args.experiment), indent=2))
    elif args.base_dir is None:
        parser.error("--base-dir required")
    elif args.mode in ("preflight", "start"):
        audit = preflight(args.base_dir, args.experiment)
        if args.mode == "start":
            with output_paths(args.base_dir, args.experiment)[3].open("x") as stream:
                json.dump(audit, stream, indent=2)
        print(json.dumps(audit["costs"], indent=2))
    else:
        summarize(args.base_dir, args.experiment)


if __name__ == "__main__":
    main()
