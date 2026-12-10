"""Exp86 lineage, provenance and evaluation-integrity evidence. No training calls."""
import argparse
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from nanochat.datapipe import doc_key, doc_text, suite_signature, exclude_signature, NGRAM, NGRAM_SHORT
from nanochat import rl
from scripts.exp81_control import sha256_file
from scripts.exp82_replication import checkpoint, official_result, verify_stage as exp82_stage
from scripts.exp83_refinement import stage_check, TAGS
from scripts.exp86_87_math_refinement import parent_check, validate_child, validate_report
from scripts.research_assurance import inspect_manifests, distinct_stages, manifest_path
from scripts.rl_output_diagnostic import read_jsonl, write_new
from scripts.evaluation_integrity import (synthetic_controls, inspect_records, independent_score,
                                         paired_bootstrap, review_sample, COUNTS)
from tasks.eval_suite import load_suite, public_view

ROOT = Path(__file__).resolve().parents[1]
COURSE = "a5c7c4a7b1d650e1f2e990788f28ffd1d75088e0"
EXP84 = "d12_exp84_exp83control_code_rl_2p5m"
EXP86 = "d12_exp86_exp84_math_rl_2p5m"
PROTECTED = ["nanochat/" + s for s in ("compute.py", "inference.py", "execution.py", "datapipe.py", "engine.py", "optim.py", "rl.py", "rl_exclude.json", "tokenizer.py")]
PROTECTED += ["scripts/" + s for s in ("prepare_data.py", "chat_rl.py", "tok_train.py", "evaluate.py", "check_flops.py")]
PROTECTED += ["tasks/" + s + ".py" for s in ("gsm8k", "mbpp", "metamath", "tinygsm", "smoltalk", "magicoder", "eval_suite")]
PROTECTED += ["solvers/default.py"]


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def provenance():
    import hashlib
    files = PROTECTED + git("ls-tree", "-r", "--name-only", COURSE, "data/val").decode().splitlines()
    checks = {}
    for path in files:
        original = git("show", f"{COURSE}:{path}")
        checks[path] = {"course_sha256": hashlib.sha256(original).hexdigest(), "runtime_sha256": sha256_file(ROOT / path)}
        if checks[path]["course_sha256"] != checks[path]["runtime_sha256"]:
            raise ValueError(f"Protected file differs from course revision {COURSE}: {path}")
    modules = {}
    for path in PROTECTED + ["nanochat/gpt.py", "nanochat/checkpoint_manager.py"]:
        if not path.endswith(".py"):
            continue
        # Entry scripts run argparse at import; protected content is hashed above.
        if path.startswith("scripts/") and path not in ("scripts/evaluate.py", "scripts/prepare_data.py"):
            continue
        module = importlib.import_module(path[:-3].replace("/", "."))
        location = Path(module.__file__).resolve()
        if location != (ROOT / path).resolve():
            raise ValueError(f"Runtime import shadowing: {path}: {location}")
        modules[module.__name__] = str(location)
    from nanochat.inference import load_solver_class
    solver_file = Path(inspect.getfile(load_solver_class(str(ROOT / "solvers/default.py")))).resolve()
    if solver_file != ROOT / "solvers/default.py" or sys.flags.optimize:
        raise ValueError("Wrong solver import or optimized Python assertions")
    return {"course_revision": COURSE, "limitation": "Locally available course revision; no newer remote revision fetched. Current hashes/imports cannot prove historical runtime state.",
            "protected_files": checks, "runtime_imports": modules, "solver_file": str(solver_file),
            "audit_tools_sha256": {p: sha256_file(ROOT / p) for p in ("scripts/exp86_audit.py", "scripts/evaluation_integrity.py", "scripts/rl_output_diagnostic.py")},
            "model_and_loader_diff_vs_course": git("diff", COURSE, "--", "nanochat/gpt.py", "nanochat/checkpoint_manager.py").decode(),
            "python": sys.executable, "python_flags": str(sys.flags), "pythonpath": os.environ.get("PYTHONPATH"),
            "git_head": git("rev-parse", "HEAD").decode().strip(),
            "dependencies": {name: importlib.import_module(name).__version__ for name in ("torch", "numpy")}}


def lineage(root):
    root = Path(root)
    exp82_stage(root, "base")
    for kind in ("sft", "math"):
        stage_check(root, "results/exp83_sft_feasibility.json", "Exp83Control", kind)
    parent_step, parent, _ = parent_check(root, "86")
    final_step, final = checkpoint(root, "rl", EXP86)
    last = validate_child(final, parent, f"rl:{EXP84}:{parent_step}", "math", 2_500_000)
    if set(last["data"]["rl"]) != {"gsm8k"}:
        raise ValueError("Exp86 introduced a non-math RL source")
    report = official_result(EXP86, "rl")
    validate_report(report, final["compute_ledger"]["train_flops"])
    if not math.isclose(100 * report["summary"]["final_score"], 41.1561, abs_tol=.000051) or not math.isclose(100 * report["budget"]["fraction_of_budget"], 70.0768, abs_tol=.000051):
        raise ValueError("Exp86 official outcome differs from supplied report")
    expected = ["d12_exp82_seed123_base", TAGS["Exp83Control"][0], TAGS["Exp83Control"][1], EXP84, EXP86]
    stages = final["compute_ledger"]["stages"]
    if [s["model_tag"] for s in stages] != expected:
        raise ValueError("Unexpected complete Exp86 lineage")
    models, hashes, training_artifacts = [], {}, {}
    for i, stage in enumerate(stages):
        source = "base" if i == 0 else "sft" if i == 1 else "rl"
        step, meta = checkpoint(root, source, stage["model_tag"], stage["step"])
        if meta["compute_ledger"]["stages"] != stages[:i + 1]:
            raise ValueError("Inherited stage UID/record prefix differs from saved ancestor")
        folder = root / {"base": "base_checkpoints", "sft": "chatsft_checkpoints", "rl": "chatrl_checkpoints"}[source] / stage["model_tag"]
        # Hash every model and metadata; optimizer shards exist for base/SFT only.
        paths = [folder / f"model_{step:06d}.pt", folder / f"meta_{step:06d}.json"]
        if source in ("base", "sft"):
            paths.append(folder / f"optim_{step:06d}_rank0.pt")
        for path in paths:
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"Required ancestor/optimizer file missing: {path}")
            hashes[str(path)] = sha256_file(path)
        original_result = official_result(stage["model_tag"], source, step)
        validate_report(original_result, meta["compute_ledger"]["train_flops"])
        result_path = ROOT / "results" / f"{stage['model_tag']}.json"
        hashes[str(result_path)] = sha256_file(result_path)
        models.append({"spec": f"{source}:{stage['model_tag']}:{step}", "metadata": meta, "official_result": original_result,
                       "stage_uid": stage["uid"], "actual_optimizer_updates": step})
        tag = stage["model_tag"]
        available = {}
        for suffix in (".training.log", ".metrics.json", ".startup.json"):
            path = ROOT / "results" / f"{tag}{suffix}"
            if path.exists():
                available[suffix] = {"path": str(path), "sha256": sha256_file(path)}
                if suffix == ".training.log" and source == "rl":
                    updates = re.findall(r"Step (\d+) \| (math|code) \| mean reward ([\d.]+).*?tokens \| (\d+)s", path.read_text())
                    available[suffix]["rounded_reward_updates"] = updates
                    available[suffix]["contiguous_complete_updates"] = [int(r[0]) for r in updates] == list(range(1, step + 1))
                if suffix == ".startup.json" and i > 0:
                    startup = json.loads(path.read_text())
                    saved_parent = stages[i - 1]
                    parent_source = "base" if i == 1 else "sft" if i == 2 else "rl"
                    parent_folder = root / {"base": "base_checkpoints", "sft": "chatsft_checkpoints", "rl": "chatrl_checkpoints"}[parent_source] / saved_parent["model_tag"]
                    expected_files = {"model": parent_folder / f"model_{saved_parent['step']:06d}.pt",
                                      "metadata": parent_folder / f"meta_{saved_parent['step']:06d}.json",
                                      "tokenizer": root / "tokenizer/tokenizer.pkl"}
                    if "file_sha256" in startup and set(expected_files).issubset(startup["file_sha256"]):
                        matches = {k: sha256_file(v) == startup["file_sha256"][k] for k, v in expected_files.items()}
                        available[suffix]["historical_parent_hash_checks"] = matches
                        if not all(matches.values()):
                            raise ValueError(f"Saved parent bytes changed since {tag} startup audit")
        training_artifacts[tag] = available or {"status": "Stage-local logs unavailable; metadata/official runner inspection only"}
    tokenizer = root / "tokenizer/tokenizer.pkl"
    hashes[str(tokenizer)] = sha256_file(tokenizer)
    return {"models": models, "file_sha256": hashes, "parent_step": parent_step, "final_step": final_step,
            "parent_spec": f"rl:{EXP84}:{parent_step}", "final_spec": f"rl:{EXP86}:{final_step}",
            "tokenizer_sha256": hashes[str(tokenizer)], "training_ledger": final["compute_ledger"],
            "training_artifacts": training_artifacts,
            "distinct_lineage": distinct_stages([m["metadata"] for m in models]),
            "limitations": ["RL metadata records updates/tokens/rewards' compute but not every training flag or historical code revision.",
                            "RL restarts the fixed optimizer; no RL optimizer state is saved.",
                            "Pretraining and SFT optimizer histories differ from RL's fresh optimizer."]}


def datasets(root, evidence):
    root = Path(root)
    stages = evidence["training_ledger"]["stages"]
    manifest_checks = inspect_manifests(root, stages, verify_content=True)
    signature = suite_signature(["data/val"])
    from scripts.decontaminate import build_index, doc_hits
    index = build_index(load_suite("data/val"), 13, 8)
    separation, question_sets = {}, {}
    for key, entry in manifest_checks.items():
        kind, name = key.split("/")
        path = manifest_path(root, kind, name)
        manifest = json.loads(path.read_text())
        same_suite = manifest["decontamination"]["suites"] == signature
        if not same_suite or manifest["decontamination"].get("ngram") != NGRAM or manifest["decontamination"].get("ngram_short") != NGRAM_SHORT:
            raise ValueError(f"Prepared {key} decontamination suite signature differs")
        if kind == "rl" and (manifest["spec"] != rl.PROBLEM_SOURCES[name] or manifest["decontamination"].get("exclude") != exclude_signature(rl.excluded_problems(name))):
            raise ValueError(f"Fixed RL source/exclusions differ: {name}")
        if kind == "pretrain":
            # All parquet content hashes are verified above. Full residual overlap
            # rescanning is not claimed from this manifest/content check.
            separation[key] = {"content_verified": True, "residual_ngram_rescan": "not performed; manifest pipeline evidence only"}
            continue
        train, val = set(), set()
        questions = {"train": set(), "val": set()}
        hits, examples = 0, []
        for split, keys in (("train", train), ("val", val)):
            data = path.parent / f"{split}.jsonl"
            if not data.exists():
                continue
            for line in data.open():
                doc = json.loads(line)
                keys.add(doc_key(doc))
                users = [m for m in doc["messages"] if m["role"] == "user"]
                if users:
                    questions[split].add(doc_key({"messages": users[:1]}))
                if split == "train":
                    matches = doc_hits(doc_text(doc), index, 13, 8)
                    if matches:
                        hits += 1
                        if len(examples) < 20:
                            examples.append({"document_key": doc_key(doc), "validation_ids": sorted(matches)})
        separation[key] = {"exact_train_val_overlap": len(train & val), "unique_train": len(train),
                           "unique_val": len(val), "training_documents_with_validation_ngram_hits": hits,
                           "hit_examples": examples, "interpretation": "Hits need context review; zero n-gram hits does not prove zero semantic or hidden-test overlap."}
        question_sets[key] = questions
    cross = {f"{a}/val vs {b}/train": len(av["val"] & bv["train"])
             for a, av in question_sets.items() for b, bv in question_sets.items() if a != b}
    return {"manifests": manifest_checks, "separation": separation,
            "cross_prepared_validation_to_training_question_overlap": cross,
            "holdout_warning": "Prepared validation splits may overlap another SFT/RL source's training questions; they are not automatically independent holdouts.",
            "limits": "No access to hidden tests; original upstream raw inputs and residual pretraining overlap are not independently revalidated."}


def analyze(directory):
    directory = Path(directory)
    items = load_suite("data/val")
    from nanochat.tokenizer import get_tokenizer
    tokenizer = get_tokenizer()
    prompt_ids = {item["id"]: tokenizer.render_for_completion({"messages": [
        {"role": "user", "content": item["question"]}, {"role": "assistant", "content": ""}]}) for item in items}
    enriched = {}
    summaries = {}
    plain_inference_flops = 0.0
    for label, tag in (("before", EXP84), ("after", EXP86)):
        prefix = directory / tag
        rows = read_jsonl(str(prefix) + ".records.jsonl")
        prompt_mismatch = [r["id"] for r in rows if r.get("prompt_token_ids") != prompt_ids[r["id"]]]
        detailed = inspect_records(rows, items)
        enriched[label] = detailed
        write_new(str(prefix) + ".integrity.jsonl", "".join(json.dumps(r) + "\n" for r in detailed))
        write_new(str(prefix) + ".review_queue.jsonl", "".join(json.dumps(r) + "\n" for r in review_sample(detailed)))
        summary = json.loads(Path(str(prefix) + ".summary.json").read_text())
        reference = official_result(tag, "rl")
        score = independent_score(detailed)
        disagreements = [r["id"] for r in detailed if not r["official_rescore_agrees"]]
        flagged = [r for r in detailed if r["correct"] and r["integrity_flags"]]
        plain = json.loads((directory / f"{tag}.official.json").read_text())
        validate_report(plain, reference["budget"]["total_flops"])
        normalized = read_jsonl(directory / f"{tag}.official.records.jsonl")
        independent_score(normalized)
        plain_inference_flops += sum(r["flops"] for r in normalized)
        plain_ids = {r["id"]: r for r in normalized}
        drift = [r["id"] for r in detailed if r["correct"] != plain_ids[r["id"]]["correct"] or r["output"] != plain_ids[r["id"]]["output"]]
        subset_results = {}
        for subset, n in COUNTS.items():
            selected = [r for r in detailed if f"{r['family']}/{r['subset']}" == subset]
            accuracy = sum(r["correct"] for r in selected) / n
            subset_results[subset] = {"recomputed_accuracy": accuracy, "n": n,
                                     "original_accuracy": reference["summary"]["subsets"][subset]["accuracy"],
                                     "plain_official_accuracy": plain["summary"]["subsets"][subset]["accuracy"]}
        summaries[label] = {"independent_score": score, "subsets": subset_results, "official_capture_score": summary["official_scoring_summary"]["final_score"],
            "original_reference_score": reference["summary"]["final_score"], "plain_official_score": plain["summary"]["final_score"],
            "normalized_vs_capture_drift_ids": drift, "rescore_disagreement_ids": disagreements,
            "actual_prompt_token_mismatch_ids": prompt_mismatch,
            "all_aggregate_scores_equal": all(math.isclose(score, x, abs_tol=1e-12) for x in (summary["official_scoring_summary"]["final_score"], reference["summary"]["final_score"], plain["summary"]["final_score"])),
            "flagged_accepted_ids": [r["id"] for r in flagged],
            "flagged_accepted_score_weight_upper_bound_points": sum(100 / (4 * COUNTS[f"{r['family']}/{r['subset']}"]) for r in flagged),
            "interpretation": "Flagged answers are review candidates, not automatically wrong; weight sum is not a corrected score."}
    result = {"by_model": summaries, "paired_bootstrap": paired_bootstrap(enriched["before"], enriched["after"]),
              "diagnostic_inference_flops_raw_captures": sum(r["flops"] for rows in enriched.values() for r in rows),
              "diagnostic_inference_flops_plain_evaluations": plain_inference_flops,
              "pending": "Manual semantic/adversarial inspection of review_queue records is required; controls alone do not establish affected Exp86 problems."}
    write_new(directory / "integrity_summary.json", json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("local", "cpu", "gpu-check", "analyze"))
    p.add_argument("--base-dir", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    if args.mode in ("local", "cpu"):
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_new(args.output_dir / "provenance.json", json.dumps(provenance(), indent=2))
        write_new(args.output_dir / "synthetic_controls.json", json.dumps(synthetic_controls(), indent=2))
        if args.mode == "cpu":
            if args.base_dir is None:
                p.error("--base-dir required")
            os.environ["NANOCHAT_BASE_DIR"] = str(args.base_dir.resolve())
            ev = lineage(args.base_dir)
            write_new(args.output_dir / "lineage.json", json.dumps(ev, indent=2))
            write_new(args.output_dir / "datasets.json", json.dumps(datasets(args.base_dir, ev), indent=2))
    elif args.mode == "gpu-check":
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_new(args.output_dir / "provenance.json", json.dumps(provenance(), indent=2))
        evidence = json.loads((args.output_dir.parent / "cpu/lineage.json").read_text())
        for path, expected in evidence["file_sha256"].items():
            if sha256_file(path) != expected:
                raise ValueError(f"Checkpoint/tokenizer changed since CPU audit: {path}")
        # A machine-readable shell selector, without sampling or model loading.
        write_new(args.output_dir / "specs.json", json.dumps({k: evidence[k] for k in ("parent_spec", "final_spec", "parent_step", "tokenizer_sha256")}, indent=2))
    else:
        analyze(args.output_dir)


if __name__ == "__main__":
    main()
