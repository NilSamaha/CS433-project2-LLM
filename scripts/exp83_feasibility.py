"""CPU-only, training-split feasibility for one Exp83 SFT treatment and its control.

Use either the historical Exp82 prefix audit or an explicitly labelled CPU replay.
No validation examples, model weights, training, or evaluation are used here.
"""

import argparse
import json
import os
from pathlib import Path

from nanochat.sft_token_sampler import SOURCES, build_plan, example_metrics, render_plan_batch
from nanochat.tokenizer import get_tokenizer
from scripts.exp34_sft_dry_run import sha256_file
from scripts.sft_token_census import load_training_sources


STEPS = 50
SLOTS = STEPS * 512 * 1024


def make_targets(audit, *, replay=False):
    steps = audit["simulated_steps" if replay else "optimizer_updates"]
    if (steps, audit["consumed_microbatches"], audit["target_slots"]) != (50, 800, SLOTS):
        raise ValueError("Exp82 audit does not cover exactly 50 consumed SFT updates")
    counts = audit["source_supervised_tokens"]
    if set(counts) != set(SOURCES) or sum(counts.values()) != audit["supervised_targets"]:
        raise ValueError("Exp82 source supervision does not sum to the consumed target mask")
    control = {source: counts[source] / audit["supervised_targets"] for source in SOURCES}
    # One prespecified moderate reallocation: double MBPP, raise TinyGSM by 25%,
    # hold GSM8K's measured share, and fund both changes from SmolTalk.
    treatment = dict(control)
    treatment["mbpp"] *= 2
    treatment["tinygsm"] *= 1.25
    treatment["smoltalk"] = 1 - sum(treatment[s] for s in SOURCES if s != "smoltalk")
    if treatment["smoltalk"] <= 0:
        raise ValueError("No positive SmolTalk allocation remains")
    return {"Exp83Control": control, "Exp83Treatment": treatment}


def make_feasibility(base_dir, audit_path, census_path, *, replay=False):
    audit = json.loads(Path(audit_path).read_text(encoding="utf-8"))
    census = json.loads(Path(census_path).read_text(encoding="utf-8"))
    if replay:
        if audit.get("tokenizer_sha256") != census["tokenizer_sha256"] or "optimizer_updates" in audit:
            raise ValueError("Expected a CPU prefix replay with the current tokenizer")
    elif audit.get("model_tag") != "d12_exp82_seed123_sft50" or audit.get("parent") != "base:d12_exp82_seed123_base:5040":
        raise ValueError("Expected the completed Exp82 SFT audit and parent")
    if audit.get("data_fingerprints") != {s: census["manifests"][s]["fingerprint"] for s in SOURCES}:
        raise ValueError("Exp82 audit and Exp34 census have different prepared data")
    tasks, manifests = load_training_sources(base_dir)
    if manifests != census["manifests"]:
        raise ValueError("Current prepared training manifests differ from Exp34 census")
    tokenizer_path = Path(base_dir) / "tokenizer/tokenizer.pkl"
    tokenizer_hash = sha256_file(tokenizer_path)
    if tokenizer_hash != census["tokenizer_sha256"]:
        raise ValueError("Fixed tokenizer differs from Exp34 census")
    train_hashes = {}
    for source in SOURCES:
        folder = Path(base_dir) / "data/sft" / source
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        train_hashes[source] = sha256_file(folder / "train.jsonl")
        expected = next(item["content_sha256"] for item in manifest["outputs"] if item["file"] == "train.jsonl")
        if train_hashes[source] != expected:
            raise ValueError(f"Prepared {source} bytes differ from its manifest")
    os.environ["NANOCHAT_BASE_DIR"] = str(Path(base_dir).resolve())
    tokenizer = get_tokenizer()
    metrics = {s: [example_metrics(tokenizer, tasks[s][i], 1025) for i in range(len(tasks[s]))]
               for s in SOURCES}
    targets = make_targets(audit, replay=replay)
    plans = {}
    for name, shares in targets.items():
        plan = build_plan(tasks, tokenizer, shares, steps=STEPS, mbpp_max_passes=12, cache=metrics)
        for micro in (0, 400, 799):
            x, y = render_plan_batch(plan, tasks, tokenizer, micro)
            if tuple(x.shape) != (32, 1024) or int((y != -1).sum()) == 0:
                raise ValueError(f"Invalid replayed microbatch: {name}:{micro}")
        plans[name] = plan
    reference = audit["source_supervised_tokens"]
    control, treatment = plans["Exp83Control"], plans["Exp83Treatment"]
    def relative(actual, expected):
        return (actual - expected) / expected
    differences = {
        "reference_supervised_to_control": relative(control["supervised_target_tokens"], audit["supervised_targets"]),
        "reference_supervised_to_treatment": relative(treatment["supervised_target_tokens"], audit["supervised_targets"]),
        "control_to_treatment_supervised": relative(treatment["supervised_target_tokens"], control["supervised_target_tokens"]),
        "reference_gsm8k_to_treatment": relative(treatment["families"]["gsm8k"]["supervised_tokens"], reference["gsm8k"]),
        "reference_mbpp_to_treatment": relative(treatment["families"]["mbpp"]["supervised_tokens"], reference["mbpp"]),
        "reference_tinygsm_to_treatment": relative(treatment["families"]["tinygsm"]["supervised_tokens"], reference["tinygsm"]),
    }
    acceptable = (all(p["status"] == "feasible" for p in plans.values())
                  and all(abs(differences[k]) <= .05 for k in (
                      "reference_supervised_to_control", "reference_supervised_to_treatment",
                      "control_to_treatment_supervised", "reference_gsm8k_to_treatment"))
                  and 0.75 <= differences["reference_mbpp_to_treatment"] <= 1.25
                  and 0.15 <= differences["reference_tinygsm_to_treatment"] <= 0.35)
    for task in tasks.values():
        if task._file is not None:
            task._file.close()
    reference_key = "reference_replay_sha256" if replay else "reference_audit_sha256"
    return {"status": "feasible" if acceptable else "needs_revision", reference_key: sha256_file(audit_path),
            "reference_xy_prefix_sha256": audit["xy_prefix_sha256"], "reference_supervised_targets": audit["supervised_targets"],
            "reference_source_supervised_tokens": reference, "reference_source_examples": audit["source_examples"],
            "reference_target_slots": audit["target_slots"], "census_sha256": sha256_file(census_path),
            "tokenizer_sha256": tokenizer_hash, "manifests": manifests,
            "train_jsonl_sha256": train_hashes, "matched_training_target_slots": SLOTS,
            "differences_fraction": differences, "candidates": plans,
            "acceptance": "Each plan feasible, MBPP max 12 exposures, supervised totals and GSM8K within 5%; MBPP +75–125%, TinyGSM +15–35%."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", required=True)
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--exp82-audit", default="results/d12_exp82_seed123_sft50.prefix_audit.json")
    reference.add_argument("--prefix-replay", help="Training-only CPU replay produced by sft_token_census")
    parser.add_argument("--census", default="results/exp34_sft_token_census.json")
    parser.add_argument("--output", default="results/exp83_sft_feasibility.json")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error(f"Refusing to overwrite existing feasibility result: {output}")
    result = make_feasibility(args.base_dir, args.prefix_replay or args.exp82_audit, args.census,
                              replay=args.prefix_replay is not None)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, separators=(",", ":"), sort_keys=True)
        stream.write("\n")
    for name, plan in result["candidates"].items():
        print(name, plan["actual_supervised_shares"], "supervised", plan["supervised_target_tokens"],
              "padding", plan["padding_target_tokens"], "MBPP max", plan["exposure"]["mbpp"]["max_exposure"])
    print("Exp83 CPU feasibility:", result["status"], result["differences_fraction"])
    if args.prefix_replay:
        print("Replayed input/target SHA256:", result["reference_xy_prefix_sha256"])
        print("Control inventory SHA256:", result["candidates"]["Exp83Control"]["rows_sha256"])
    if args.prefix_replay and result["status"] != "feasible":
        raise SystemExit("Infeasible fresh inventory, stopping before training")


if __name__ == "__main__":
    main()
