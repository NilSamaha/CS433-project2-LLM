"""Matched final 2.5M math-RL stages (Exp86–88); no parent steps are assumed."""

import argparse
from contextlib import redirect_stdout
import json
import math
from pathlib import Path
import re
import sys
import time

from nanochat import rl
from nanochat.datapipe import exclude_signature, read_manifest
from scripts.exp81_control import prepared_jsonl_hash, sha256_file
from scripts.exp82_replication import checkpoint, official_result, check_manifest_fingerprints
from scripts.exp83_refinement import stage_check, TAGS
from scripts.exp84_85_code_horizon import PARENT, PARENT_STEP, PARENT_COST, PARENT_UID, SUBSETS
from scripts.plan_budget import build_model, stage_cost

TOKENS = 2_500_000
EXPERIMENTS = {
    "86": ("d12_exp86_exp84_math_rl_2p5m", "d12_exp84_exp83control_code_rl_2p5m", 2_500_000, 38.7957, 69.9900),
    "87": ("d12_exp87_exp83control_math_rl_2p5m", "d12_exp83_control_code_rl_5m", 5_000_000, 38.7594, 70.0781),
    "88": ("d12_exp88_exp85_math_rl_2p5m", "d12_exp85_exp83control_code_rl_7p5m", 7_500_000, 38.8655, 70.1660),
}


def validate_report(report, total=None):
    summary, budget = report["summary"], report["budget"]
    if set(summary["subsets"]) != set(SUBSETS):
        raise ValueError("Wrong official subsets")
    for name, n in SUBSETS.items():
        item = summary["subsets"][name]
        if item["n"] != n or not 0 <= item["accuracy"] <= 1:
            raise ValueError("Wrong subset size or accuracy")
    if not math.isclose(summary["final_score"], sum(s["accuracy"] for s in summary["subsets"].values()) / 4, abs_tol=1e-12):
        raise ValueError("Official score arithmetic mismatch")
    if (not 0 < budget["total_flops"] < 3e18 or
            not math.isclose(sum(budget[k] for k in ("pretrain_flops", "sft_flops", "rl_flops")), budget["total_flops"], rel_tol=1e-12) or
            not math.isclose(budget["fraction_of_budget"], budget["total_flops"] / 3e18, rel_tol=1e-12) or
            (total is not None and not math.isclose(total, budget["total_flops"], rel_tol=1e-12))):
        raise ValueError("Official budget/ledger mismatch")


def validate_child(meta, parent, parent_id, domain, target):
    ledger, inherited = meta["compute_ledger"], parent["compute_ledger"]
    stages = ledger["stages"]
    last = stages[-1]
    uids = [s.get("uid") for s in stages]
    if (stages[:-1] != inherited["stages"] or last.get("parent") != parent_id or
            meta["model_config"] != parent["model_config"] or last["stage"] != "rl" or
            any(not u for u in uids) or len(set(uids)) != len(uids) or
            last[f"{domain}_tokens"] < target or last[f"{'code' if domain == 'math' else 'math'}_tokens"] != 0 or
            last["flops"] <= 0 or not 0 < ledger["train_flops"] < 3e18 or
            not math.isclose(ledger["train_flops"], inherited["train_flops"] + last["flops"], rel_tol=1e-12) or
            not math.isclose(ledger["train_flops"], sum(s["flops"] for s in stages), rel_tol=1e-12)):
        raise ValueError("Incorrect inherited ancestry, UIDs, tokens or FLOP ledger")
    return last


def budget(experiment, parent_total=None):
    planned = stage_cost({"stage": "rl", "math_tokens": TOKENS}, build_model({}))[1]
    if parent_total is None and Path(f"results/{EXPERIMENTS[experiment][1]}.json").exists():
        parent_report = official_result(EXPERIMENTS[experiment][1], "rl")
        validate_report(parent_report)
        parent_total = parent_report["budget"]["total_flops"]
    # Math-RL observation from the same base/SFT lineage is a runtime guard only.
    sft = Path(f"results/{TAGS['Exp83Control'][0]}.json")
    observed = None
    if sft.exists():
        observed = (PARENT_COST - official_result(TAGS["Exp83Control"][0], "sft", 50)["budget"]["total_flops"]) * TOKENS / 30e6
        if observed <= 0:
            raise ValueError("Invalid observed math-RL reference cost")
    guard = 1.2 * max(planned, observed or 0)
    if parent_total is None:
        return {"planned_increment": planned, "guarded_increment": guard,
                "approximate_total_budget_percent": EXPERIMENTS[experiment][4] + 100 * planned / 3e18,
                "exact_parent_compute": "Resolve from actual checkpoint and official result on Kuma"}
    if parent_total + guard >= 3e18:
        raise ValueError("Guarded cumulative FLOPs exceed budget")
    return {"parent_flops": parent_total, "planned_increment": planned,
            "projected_total": parent_total + planned, "guarded_total": parent_total + guard}


def outputs(root, experiment):
    tag = EXPERIMENTS[experiment][0]
    return (Path(root) / "chatrl_checkpoints" / tag,
            *(Path("results") / f"{tag}{suffix}" for suffix in (".json", ".training.log", ".startup.json", ".metrics.json")))


def parent_check(root, experiment):
    root = Path(root)
    _, tag, target, score, fraction = EXPERIMENTS[experiment]
    for kind in ("sft", "math"):
        stage_check(root, "results/exp83_sft_feasibility.json", "Exp83Control", kind)
    _, math_meta = checkpoint(root, "rl", PARENT, PARENT_STEP)
    if (math_meta["compute_ledger"]["stages"][-1]["uid"] != PARENT_UID or
            not math.isclose(math_meta["compute_ledger"]["train_flops"], PARENT_COST, rel_tol=1e-13)):
        raise ValueError("Shared Exp83 math ancestor differs")
    step, meta = checkpoint(root, "rl", tag)  # resolves highest saved model/metadata pair
    last = validate_child(meta, math_meta, f"rl:{PARENT}:{PARENT_STEP}", "code", target)
    if set(last["data"]["rl"]) != {"tinygsm", "mbpp"}:
        raise ValueError("Parent code-RL source set differs")
    report = official_result(tag, "rl")
    validate_report(report, meta["compute_ledger"]["train_flops"])
    if (not math.isclose(100 * report["summary"]["final_score"], score, abs_tol=.000051) or
            not math.isclose(100 * report["budget"]["fraction_of_budget"], fraction, abs_tol=.000051)):
        raise ValueError("Parent official outcome differs from team report")
    check_manifest_fingerprints(root, meta["compute_ledger"]["stages"])
    return step, meta, report


def completed_math_references():
    """Exp88's completed sibling results must be original official files too."""
    reports = {}
    for exp, score, fraction in (("86", 41.1561, 70.0768), ("87", 39.3102, 70.1661)):
        report = official_result(EXPERIMENTS[exp][0], "rl")
        validate_report(report)
        if (not math.isclose(100 * report["summary"]["final_score"], score, abs_tol=.000051) or
                not math.isclose(100 * report["budget"]["fraction_of_budget"], fraction, abs_tol=.000051)):
            raise ValueError(f"Exp{exp} official outcome differs from team report")
        reports[exp] = report
    return reports


def preflight(root, experiment):
    started = time.time()
    root = Path(root)
    for path in outputs(root, experiment):
        if path.exists():
            raise FileExistsError(f"Existing output: {path}")
    references = completed_math_references() if experiment == "88" else {}
    step, meta, report = parent_check(root, experiment)
    # Verify the same permitted fixed GSM8K problem definition/exclusions as chat_rl.
    manifest = read_manifest("gsm8k", "rl")
    if (manifest["spec"] != rl.PROBLEM_SOURCES["gsm8k"] or
            manifest["decontamination"].get("exclude") != exclude_signature(rl.excluded_problems("gsm8k"))):
        raise ValueError("Fixed math-RL problem spec/exclusions differ")
    data_hash = prepared_jsonl_hash(root, "rl", "gsm8k")
    ancestor_data = meta["compute_ledger"]["stages"][-2]["data"]["rl"]
    if ancestor_data != {"gsm8k": manifest["fingerprint"]}:
        raise ValueError("Math-RL data differs from shared ancestor")
    parent_tag = EXPERIMENTS[experiment][1]
    folder = root / "chatrl_checkpoints" / parent_tag
    files = {"model": folder / f"model_{step:06d}.pt", "metadata": folder / f"meta_{step:06d}.json",
             "tokenizer": root / "tokenizer/tokenizer.pkl"}
    if any(not p.is_file() or not p.stat().st_size for p in files.values()):
        raise ValueError("Missing or empty parent/tokenizer")
    return {"parent": f"rl:{parent_tag}:{step}", "parent_step": step,
            "parent_uid": meta["compute_ledger"]["stages"][-1]["uid"],
            "parent_ledger": meta["compute_ledger"], "parent_report": report,
            "file_sha256": {k: sha256_file(p) for k, p in files.items()},
            "math_data": {"rl": ancestor_data}, "math_train_sha256": data_hash,
            **({"completed_math_references": references} if references else {}),
            "costs": budget(experiment, meta["compute_ledger"]["train_flops"]), "started_unix": started}


def finish(root, experiment):
    _, _, log_path, audit_path, metrics_path = outputs(root, experiment)
    if metrics_path.exists():
        raise FileExistsError(metrics_path)
    audit = json.loads(audit_path.read_text())
    parent_step, parent, parent_report = parent_check(root, experiment)
    if parent_step != audit["parent_step"] or parent["compute_ledger"] != audit["parent_ledger"] or parent_report != audit["parent_report"]:
        raise ValueError("Parent changed since startup")
    step, meta = checkpoint(Path(root), "rl", EXPERIMENTS[experiment][0])
    last = validate_child(meta, parent, audit["parent"], "math", TOKENS)
    if last["data"] != audit["math_data"]:
        raise ValueError("New math-RL data fingerprints differ")
    report = official_result(EXPERIMENTS[experiment][0], "rl")
    validate_report(report, meta["compute_ledger"]["train_flops"])
    records = [{"step": int(a), "reward_rounded": float(b), "elapsed_seconds_rounded": int(c)}
               for a, b, c in re.findall(r"Step (\d+) \| math \| mean reward ([\d.]+).*?tokens \| (\d+)s", log_path.read_text())]
    if not records or [r["step"] for r in records] != list(range(1, step + 1)):
        raise ValueError("Incomplete math-RL reward/update log")
    metrics = {"parent": audit["parent"], "parent_uid": audit["parent_uid"], "target_math_tokens": TOKENS,
               "realized_math_tokens": last["math_tokens"], "optimizer_updates": step,
               "new_rl_flops": last["flops"], "cumulative_flops": meta["compute_ledger"]["train_flops"],
               "training_reward_updates": records,
               "training_seconds_through_last_update_rounded": records[-1]["elapsed_seconds_rounded"],
               "wall_seconds_including_preflight_and_evaluation": time.time() - audit["started_unix"],
               "parent_score": parent_report["summary"]["final_score"], "final_score": report["summary"]["final_score"],
               "score_change_points": 100 * (report["summary"]["final_score"] - parent_report["summary"]["final_score"]),
               "subsets": {name: {"parent_accuracy": parent_report["summary"]["subsets"][name]["accuracy"],
                                   "accuracy": report["summary"]["subsets"][name]["accuracy"],
                                   "change_points": 100 * (report["summary"]["subsets"][name]["accuracy"] - parent_report["summary"]["subsets"][name]["accuracy"])}
                           for name in SUBSETS}}
    with metrics_path.open("x") as stream:
        json.dump(metrics, stream, indent=2)
    print(json.dumps(metrics | {"training_reward_updates": f"{len(records)} records saved"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("budget", "preflight", "start", "finish"))
    parser.add_argument("--experiment", choices=tuple(EXPERIMENTS), required=True)
    parser.add_argument("--base-dir", type=Path)
    args = parser.parse_args()
    if args.mode == "budget":
        print(json.dumps(budget(args.experiment), indent=2))
        return
    if args.base_dir is None:
        parser.error("--base-dir required")
    # datapipe helpers resolve their paths through the standard environment.
    import os
    os.environ["NANOCHAT_BASE_DIR"] = str(args.base_dir.resolve())
    if args.mode in ("preflight", "start"):
        with redirect_stdout(sys.stderr):
            audit = preflight(args.base_dir, args.experiment)
        print(json.dumps(audit, indent=2), file=sys.stderr)
        if args.mode == "start":
            with outputs(args.base_dir, args.experiment)[3].open("x") as stream:
                json.dump(audit, stream, indent=2)
            print(audit["parent_step"])  # integer-only interface for shell substitution
    else:
        finish(args.base_dir, args.experiment)


if __name__ == "__main__":
    main()
