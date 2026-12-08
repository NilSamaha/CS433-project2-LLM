"""Read-only preflight and post-stage checks for the paired Exp81 SFT schedules."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from nanochat.compute import TOTAL_BUDGET_FLOPS
from scripts.evaluate import OFFICIAL_CONFIG
from scripts.plan_budget import build_model, stage_cost


BASE_TAG = "d12_exp48_code_heavy_long_base"
MIXTURE = "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1"
STEPS = 50
SCHEDULES = {"control": 50, "treatment": 85}
TAGS = {
    "control": ("d12_exp81_control_sft50", "d12_exp81_control_math_rl_30m"),
    "treatment": ("d12_exp81_schedule85_stop50_sft", "d12_exp81_schedule85_stop50_math_rl_30m"),
}
REFERENCE_SFT = "d12_exp69_sft50_sft"
REFERENCE_RL = "d12_exp69_sft50_math_rl_30m"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepared_jsonl_hash(root, kind, source):
    folder = root / "data" / kind / source
    manifest = read_json(folder / "manifest.json")
    train = next((record for record in manifest["outputs"] if record["file"] == "train.jsonl"), None)
    if train is None:
        raise ValueError(f"Prepared {kind}/{source} has no train.jsonl output")
    actual = sha256_file(folder / "train.jsonl")
    if actual != train["content_sha256"]:
        raise ValueError(f"Prepared {kind}/{source} bytes differ from manifest")
    return actual


def official_result(tag, source, step=None):
    report = read_json(Path("results") / f"{tag}.json")
    expected = f"{source}:{tag}" + (f":{step}" if source == "sft" else "")
    if (report["model"] != expected or report["suite"] != "data/val" or
            report["config"] != OFFICIAL_CONFIG or report["summary"]["num_problems"] != 638):
        raise ValueError(f"Not the expected official full greedy result: {tag}")
    return report


def projected_costs():
    model = build_model({})
    base = stage_cost({"stage": "pretraining", "steps": 5040, "batch_size": 512}, model)[1]
    sft = stage_cost({"stage": "sft", "steps": STEPS, "batch_size": 512}, model)[1]
    planned_rl = stage_cost({"stage": "rl", "math_tokens": 30_000_000}, model)[1]
    reference_sft = official_result(REFERENCE_SFT, "sft", STEPS)
    reference_rl = official_result(REFERENCE_RL, "rl")
    observed_rl = reference_rl["budget"]["total_flops"] - reference_sft["budget"]["total_flops"]
    if not math.isclose(base, reference_sft["budget"]["pretrain_flops"], rel_tol=1e-9):
        raise ValueError("Planner base cost differs from historical base ledger")
    if not math.isclose(sft, reference_sft["budget"]["sft_flops"], rel_tol=1e-9):
        raise ValueError("Planner 50-step SFT cost differs from Exp69 ledger")
    guarded_rl = 1.2 * max(planned_rl, observed_rl)
    if base + sft + guarded_rl >= TOTAL_BUDGET_FLOPS:
        raise ValueError("Exp81 stage exceeds strict FLOP budget with RL headroom")
    return {"base": base, "sft_50": sft, "rl_plan": planned_rl,
            "rl_observed_exp69": observed_rl, "guarded_rl": guarded_rl,
            "model_projected": base + sft + max(planned_rl, observed_rl),
            "model_with_margin": base + sft + guarded_rl,
            "incremental_exploration_two_sft_rl_runs": 2 * (sft + max(planned_rl, observed_rl))}


def parent_provenance(root):
    root = Path(root)
    base_dir = root / "base_checkpoints" / BASE_TAG
    files = {"base_model": base_dir / "model_005040.pt",
             "base_optimizer": base_dir / "optim_005040_rank0.pt",
             "base_meta": base_dir / "meta_005040.json",
             "tokenizer": root / "tokenizer" / "tokenizer.pkl"}
    for label, path in files.items():
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing parent or tokenizer: {label}: {path}")
    meta = read_json(files["base_meta"])
    ledger = meta["compute_ledger"]
    base_stage = ledger["stages"][-1]
    if (meta.get("step") != 5040 or len(ledger["stages"]) != 1 or
            base_stage["stage"] != "base_train" or base_stage["model_tag"] != BASE_TAG or
            base_stage["step"] != 5040 or
            not math.isclose(ledger["train_flops"], projected_costs()["base"], rel_tol=1e-9)):
        raise ValueError("Exp48 base checkpoint identity or ledger differs from plan")
    config = meta["model_config"]
    if (config["n_layer"], config["n_embd"], config["n_head"],
            config["sequence_len"], config["window_pattern"]) != (12, 768, 6, 1024, "L"):
        raise ValueError("Unexpected Exp48 base architecture")
    original = read_json(root / "chatsft_checkpoints" /
                         "d12_exp48_code_heavy_long_sft" / "meta_000085.json")
    original_stage = original["compute_ledger"]["stages"][-1]
    if original_stage["parent"] != f"base:{BASE_TAG}:5040" or original_stage["mixture"] != MIXTURE:
        raise ValueError("Original Exp48 SFT lineage or mixture differs")
    referenced = [base_stage["data"]["pretrain"], original_stage["data"]["sft"]]
    manifest_hashes = {}
    for kind, source_map in zip(("pretrain", "sft"), referenced):
        for name, fingerprint in source_map.items():
            manifest_path = root / "data" / (name if kind == "pretrain" else f"sft/{name}") / "manifest.json"
            manifest = read_json(manifest_path)
            if manifest["fingerprint"] != fingerprint:
                raise ValueError(f"Data fingerprint changed: {kind}/{name}")
            manifest_hashes[f"{kind}/{name}"] = fingerprint
    data_bytes = {f"sft/{source}": prepared_jsonl_hash(root, "sft", source)
                  for source in ("gsm8k", "mbpp", "tinygsm", "smoltalk")}
    data_bytes["rl/gsm8k"] = prepared_jsonl_hash(root, "rl", "gsm8k")
    historical_path = root / "chatsft_checkpoints" / REFERENCE_SFT / "meta_000050.json"
    historical_available = historical_path.is_file()
    if historical_available:
        historical = read_json(historical_path)
        user = historical["user_config"]
        stage = historical["compute_ledger"]["stages"][-1]
        if ((user["source"], user["model_tag"], user["model_step"], user["num_iterations"],
             user["mixture"], user["batch_size"], user["device_batch_size"]) !=
            ("base", BASE_TAG, 5040, 50, MIXTURE, 512, 32) or
                stage["parent"] != f"base:{BASE_TAG}:5040" or
                stage["data"]["sft"] != referenced[1]):
            raise ValueError("Historical Exp69 SFT metadata differs from runner or prepared data")
    tokenizer_hash = sha256_file(files["tokenizer"])
    census = read_json("results/exp34_sft_token_census.json")
    if tokenizer_hash != census["tokenizer_sha256"]:
        raise ValueError("Tokenizer differs from fixed Exp34 census")
    return {"parent": f"base:{BASE_TAG}:5040", "base_train_flops": ledger["train_flops"],
            "file_sha256": {label: sha256_file(path) for label, path in files.items()},
            "data_fingerprints": manifest_hashes, "training_jsonl_sha256": data_bytes,
            "tokenizer_sha256": tokenizer_hash,
            "historical_exp69_metadata_available": historical_available,
            "seed": 42, "mixture": MIXTURE, "batch_size": 512,
            "device_batch_size": 32, "sequence_len": 1024, "grad_accum_steps": 16}


def compare_audits(control, treatment):
    c, t = read_json(control), read_json(treatment)
    fixed = ("parent", "data_fingerprints", "rng_seed", "seed", "stop_iterations",
             "grad_accum_steps", "optimizer_updates", "consumed_microbatches",
             "prefetched_unconsumed_microbatches",
             "xy_prefix_sha256", "sample_multiplicities_sha256", "source_examples",
             "source_rendered_tokens", "source_supervised_tokens", "target_slots",
             "supervised_targets", "nonloss_targets_including_padding", "initial_lrs",
             "optimizer_kinds", "rng_state_sha256")
    for key in fixed:
        if c[key] != t[key]:
            raise ValueError(f"SFT conditions differ on controlled property {key}")
    if (c["schedule_iterations"], t["schedule_iterations"], c["optimizer_updates"],
            c["consumed_microbatches"], c["grad_accum_steps"],
            c["prefetched_unconsumed_microbatches"]) != (50, 85, 50, 800, 16, 1):
        raise ValueError("SFT update count or LR horizons differ from Exp81 design")
    if any([record["step"] for record in audit["steps"]] != list(range(1, 51)) for audit in (c, t)):
        raise ValueError("SFT audit is missing an applied optimizer update")
    if [s["xy_sha256"] for s in c["steps"]] != [s["xy_sha256"] for s in t["steps"]]:
        raise ValueError("Per-step packed x/y tensors differ")
    if [s["muon_momentum"] for s in c["steps"]] != [s["muon_momentum"] for s in t["steps"]]:
        raise ValueError("Muon momentum schedule differs")
    c_lrs = [s["applied_lr_multiplier"] for s in c["steps"]]
    t_lrs = [s["applied_lr_multiplier"] for s in t["steps"]]
    if c_lrs == t_lrs or not all(0 <= x <= 1 for x in c_lrs + t_lrs):
        raise ValueError("Intended learning-rate trajectories were not separated")
    for horizon, observed in ((50, c_lrs), (85, t_lrs)):
        audit = c if horizon == 50 else t
        for step, actual in enumerate(observed, start=1):
            progress = min(1.0, (step * 16 + 1) / (horizon * 16))
            expected = 1.0 if progress <= 0.5 else 2.0 * (1.0 - progress)
            if not math.isclose(actual, expected, abs_tol=1e-10):
                raise ValueError(f"Unexpected LR multiplier at step {step} of {horizon}-step schedule")
            boundary_progress = min(1.0, step / horizon)
            boundary = 1.0 if boundary_progress <= 0.5 else 2.0 * (1.0 - boundary_progress)
            record = audit["steps"][step - 1]
            if not math.isclose(record["theoretical_boundary_lr_multiplier"], boundary, abs_tol=1e-10):
                raise ValueError("Theoretical checkpoint-boundary schedule value differs")
            if len(record["applied_group_lrs"]) != len(audit["initial_lrs"]):
                raise ValueError("Applied LR group count differs")
            for initial, applied in zip(audit["initial_lrs"], record["applied_group_lrs"]):
                if not math.isclose(applied, initial * actual, rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError("Recorded LR was not applied to the optimizer group")
        if (not math.isclose(audit["last_applied_lr_multiplier"], observed[-1], abs_tol=1e-10) or
                not math.isclose(audit["checkpoint_boundary_lr_multiplier"],
                                 audit["steps"][-1]["theoretical_boundary_lr_multiplier"], abs_tol=1e-10)):
            raise ValueError("Final applied LR and checkpoint-boundary LR were conflated")
    return {"matched_xy_prefix_sha256": c["xy_prefix_sha256"],
            "source_examples": c["source_examples"],
            "source_supervised_tokens": c["source_supervised_tokens"],
            "supervised_targets": c["supervised_targets"],
            "control_applied_lr_multipliers": c_lrs, "treatment_applied_lr_multipliers": t_lrs,
            "control_boundary_multiplier": c["checkpoint_boundary_lr_multiplier"],
            "treatment_boundary_multiplier": t["checkpoint_boundary_lr_multiplier"]}


def compare_conditions(root, control_audit, treatment_audit, control_parent, treatment_parent):
    root = Path(root)
    if read_json(control_parent) != read_json(treatment_parent):
        raise ValueError("Base model, optimizer, tokenizer or manifests changed between conditions")
    left = read_json(root / "chatsft_checkpoints" / TAGS["control"][0] / "meta_000050.json")
    right = read_json(root / "chatsft_checkpoints" / TAGS["treatment"][0] / "meta_000050.json")
    excluded = {"num_iterations", "stop_after_iterations", "output_tag", "prefix_audit_output"}
    for meta in (left, right):
        if meta["compute_ledger"]["stages"][-1]["parent"] != f"base:{BASE_TAG}:5040":
            raise ValueError("SFT conditions do not share the same base parent")
    left_config = {k: v for k, v in left["user_config"].items() if k not in excluded}
    right_config = {k: v for k, v in right["user_config"].items() if k not in excluded}
    if left_config != right_config:
        raise ValueError("SFT CLI configurations differ beyond the intended schedule")
    if left["model_config"] != right["model_config"]:
        raise ValueError("SFT model architecture differs")
    if left["compute_ledger"]["stages"][0] != right["compute_ledger"]["stages"][0]:
        raise ValueError("Inherited base ledger differs")
    return compare_audits(control_audit, treatment_audit)


def stage_check(root, condition, kind):
    root = Path(root)
    sft_tag, rl_tag = TAGS[condition]
    if kind == "sft":
        tag, folder, step = sft_tag, "chatsft_checkpoints", 50
    else:
        tag, folder, step = rl_tag, "chatrl_checkpoints", None
    directory = root / folder / tag
    found = sorted(int(p.stem.split("_")[-1]) for p in directory.glob("model_*.pt"))
    if not found or (kind == "sft" and found != [50]):
        raise ValueError(f"Expected the designated {kind} checkpoint: {directory} {found}")
    step = found[-1]  # RL also saves intermediate steps; evaluate selects the latest.
    meta = read_json(directory / f"meta_{step:06d}.json")
    ledger = meta["compute_ledger"]
    stages = ledger["stages"]
    if len(stages) != (2 if kind == "sft" else 3):
        raise ValueError("Unexpected inherited stage count")
    if (stages[0]["stage"], stages[0]["model_tag"], stages[0]["step"],
            stages[1]["stage"], stages[1]["model_tag"], stages[1]["step"]) != (
            "base_train", BASE_TAG, 5040, "sft", sft_tag, 50):
        raise ValueError("Inherited base/SFT stages differ from paired Exp81 lineage")
    last = stages[-1]
    expected_parent = (f"base:{BASE_TAG}:5040" if kind == "sft" else f"sft:{sft_tag}:50")
    if last["parent"] != expected_parent or last["model_tag"] != tag or last["step"] != step:
        raise ValueError("Checkpoint lineage differs from Exp81 design")
    if not math.isclose(sum(s["flops"] for s in stages), ledger["train_flops"], rel_tol=1e-9):
        raise ValueError("Cumulative ledger does not sum to stages")
    if ledger["train_flops"] >= TOTAL_BUDGET_FLOPS:
        raise ValueError("Strict 3e18 FLOP budget exceeded")
    report = official_result(tag, "sft" if kind == "sft" else "rl", step)
    if not math.isclose(report["budget"]["total_flops"], ledger["train_flops"], rel_tol=1e-9):
        raise ValueError("Official result and checkpoint ledger differ")
    if kind == "sft":
        user = meta["user_config"]
        if (user["num_iterations"], user["stop_after_iterations"], user["mixture"],
                user["batch_size"], user["device_batch_size"], user["load_optimizer"],
                user["require_optimizer_state"]) != (
                SCHEDULES[condition], 50, MIXTURE, 512, 32, 1, 1):
            raise ValueError("SFT hyperparameters differ from paired schedule design")
        if not (directory / "optim_000050_rank0.pt").is_file():
            raise FileNotFoundError("SFT optimizer state missing")
        if meta["sft_prefix_audit"]["xy_prefix_sha256"] != read_json(user["prefix_audit_output"])["xy_prefix_sha256"]:
            raise ValueError("Standalone SFT audit differs from checkpoint metadata")
        if not math.isclose(last["flops"], projected_costs()["sft_50"], rel_tol=1e-9):
            raise ValueError("SFT stage cost differs from 50 actual updates")
        if ledger["train_flops"] + projected_costs()["guarded_rl"] >= TOTAL_BUDGET_FLOPS:
            raise ValueError("Insufficient strict headroom for 30M math RL")
    else:
        if last["stage"] != "rl" or last["math_tokens"] < 30_000_000 or last["code_tokens"] != 0:
            raise ValueError("RL stage did not perform fixed math-only target")
    result = {"tag": tag, "step": step, "train_flops": ledger["train_flops"],
              "score": report["summary"]["final_score"], "subsets": report["summary"]["subsets"]}
    if kind == "sft":
        result["sft_realized"] = {"optimizer_updates": step, "stage_flops": last["flops"],
                                  "supervised_targets": meta["sft_prefix_audit"]["supervised_targets"],
                                  "validation_bpb": meta.get("val_bpb")}
    else:
        rollout = last["rollout_flops"]
        result["rl_realized"] = {"math_tokens": last["math_tokens"],
                                  "code_tokens": last["code_tokens"],
                                  "optimizer_updates": step, "stage_flops": last["flops"],
                                  "rollout_flops": rollout,
                                  "policy_gradient_flops": last["flops"] - rollout}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("budget")
    parent = sub.add_parser("parent")
    parent.add_argument("--base-dir", type=Path, required=True)
    parent.add_argument("--output", type=Path, required=True)
    compare = sub.add_parser("compare")
    compare.add_argument("--control", required=True)
    compare.add_argument("--treatment", required=True)
    compare.add_argument("--base-dir", type=Path, required=True)
    compare.add_argument("--control-parent", required=True)
    compare.add_argument("--treatment-parent", required=True)
    compare.add_argument("--output", type=Path, required=True)
    stage = sub.add_parser("stage")
    stage.add_argument("--base-dir", type=Path, required=True)
    stage.add_argument("--condition", choices=SCHEDULES, required=True)
    stage.add_argument("--kind", choices=("sft", "rl"), required=True)
    compare_rl = sub.add_parser("compare-rl")
    compare_rl.add_argument("--base-dir", type=Path, required=True)
    compare_rl.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "budget":
        print(json.dumps(projected_costs(), indent=2))
    elif args.command == "parent":
        record = parent_provenance(args.base_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2)
            stream.write("\n")
        print(json.dumps({"output": str(args.output), "parent": record["parent"],
                          "base_model_sha256": record["file_sha256"]["base_model"]}))
    elif args.command == "compare":
        report = compare_conditions(args.base_dir, args.control, args.treatment,
                                    args.control_parent, args.treatment_parent)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
        print(json.dumps({"output": str(args.output), "matched_xy_prefix_sha256": report["matched_xy_prefix_sha256"]}))
    elif args.command == "stage":
        print(json.dumps(stage_check(args.base_dir, args.condition, args.kind), indent=2))
    else:
        report = {condition: {kind: stage_check(args.base_dir, condition, kind)
                              for kind in ("sft", "rl")}
                  for condition in SCHEDULES}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
        print(json.dumps({"output": str(args.output),
                          "control_rl": report["control"]["rl"]["rl_realized"],
                          "treatment_rl": report["treatment"]["rl"]["rl_realized"]}))


if __name__ == "__main__":
    main()
