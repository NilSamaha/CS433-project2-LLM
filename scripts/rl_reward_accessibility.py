"""Read-only RL reward-accessibility panel on prepared training problems.

`plan` records fixed problem IDs and source fingerprints. `run` reuses the fixed
RL sampler and reward without creating an optimizer or updating a checkpoint.
Results measure stochastic reward access, not gradient quality or generalization.
"""

import argparse
import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random

import torch

from nanochat import rl
from nanochat.checkpoint_manager import load_model_spec
from nanochat.common import autodetect_device_type, compute_cleanup, compute_init
from nanochat.compute import generation_flops
from nanochat.datapipe import exclude_signature, fingerprints, read_manifest
from nanochat.engine import Engine
from nanochat.execution import execute_code
from scripts.rl_output_diagnostic import checkpoint_preflight, write_new
from tasks.eval_suite import CODE_MEMORY_BYTES, extract_math_answer, extract_program
from tasks.registry import build_task

SOURCES = ("gsm8k", "tinygsm", "mbpp")
SAMPLING = {"num_samples": rl.NUM_SAMPLES, "temperature": rl.TEMPERATURE,
            "top_k": rl.TOP_K, "max_new_tokens": rl.MAX_NEW_TOKENS}


def verify_sources():
    signatures = fingerprints(SOURCES, "rl")
    root = Path(os.environ.get("NANOCHAT_BASE_DIR") or Path.home() / ".cache" / "nanochat")
    for source in SOURCES:
        manifest = read_manifest(source, "rl")
        if (manifest["spec"] != rl.PROBLEM_SOURCES[source] or
                manifest["decontamination"].get("exclude") != exclude_signature(rl.excluded_problems(source))):
            raise ValueError(f"RL source {source} differs from fixed prepared-data specification")
        train_record = next((entry for entry in manifest["outputs"] if entry["file"] == "train.jsonl"), None)
        if train_record is None:
            raise ValueError(f"RL source {source} has no recorded train.jsonl")
        actual = hashlib.sha256()
        with (root / "data" / "rl" / source / "train.jsonl").open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                actual.update(chunk)
        if actual.hexdigest() != train_record["content_sha256"]:
            raise ValueError(f"RL source {source} training bytes differ from prepared manifest")
    return signatures


def choose_panel(tasks, per_domain=32, seed=2026):
    """Select checkable training IDs; code panel is half TinyGSM and half MBPP."""
    if per_domain < 2 or per_domain % rl.PROBLEMS_PER_STEP or per_domain % 2:
        raise ValueError("Per-domain count must be an even multiple of 16")
    desired = {"gsm8k": per_domain, "tinygsm": per_domain // 2, "mbpp": per_domain // 2}
    panel = []
    for source in SOURCES:
        rng = random.Random(f"{seed}:{source}")
        indices = list(range(len(tasks[source])))
        rng.shuffle(indices)
        selected = 0
        for index in indices:
            problem = rl.make_problem(source, index, tasks[source][index])
            if problem is None:
                continue
            panel.append({"source": source, "index": index, "id": problem["id"]})
            selected += 1
            if selected == desired[source]:
                break
        if selected != desired[source]:
            raise ValueError(f"Only {selected} checkable {source} training problems")
    return panel


def reward_statistics(rows):
    by_source = defaultdict(list)
    for row in rows:
        by_source[row["source"]].append(row)
    out = {}
    for source, group in sorted(by_source.items()):
        n = len(group)
        rewards = [value for row in group for value in row["rewards"]]
        out[source] = {
            "groups": n,
            "mean_reward": sum(rewards) / len(rewards),
            "all_incorrect": sum(sum(row["rewards"]) == 0 for row in group) / n,
            "all_correct": sum(sum(row["rewards"]) == len(row["rewards"]) for row in group) / n,
            "mixed": sum(0 < sum(row["rewards"]) < len(row["rewards"]) for row in group) / n,
            "mean_within_group_variance": sum((sum(row["rewards"]) / len(row["rewards"])) *
                                               (1 - sum(row["rewards"]) / len(row["rewards"]))
                                               for row in group) / n,
            "mean_generated_tokens": sum(row["generated_tokens_total"] for row in group) / len(rewards),
            "extraction_rate": sum(row["extracted_count"] for row in group) / len(rewards),
            "valid_code_rate": (sum(row["valid_code_count"] for row in group) / len(rewards)
                                if source != "gsm8k" else None),
            "execution_success_rate": (sum(row.get("execution_success_count", 0) for row in group) / len(rewards)
                                       if source != "gsm8k" else None),
            "reached_generation_limit_rate": sum(row.get("limit_reached_count", 0) for row in group) / len(rewards),
        }
    return out


def compare_reports(before, after):
    """Pair fixed panel groups by source and problem ID; no score selection."""
    if before["panel_sha256"] != after["panel_sha256"] or before["sampling"] != after["sampling"]:
        raise ValueError("Reward reports do not share a panel and sampling configuration")
    left = {(row["source"], row["id"]): row for row in before["per_problem"]}
    right = {(row["source"], row["id"]): row for row in after["per_problem"]}
    if left.keys() != right.keys() or len(left) != len(before["per_problem"]) or len(right) != len(after["per_problem"]):
        raise ValueError("Reward reports do not have identical unique problem IDs")
    paired = []
    for key in sorted(left):
        l, r = left[key], right[key]
        paired.append({"source": key[0], "id": key[1],
                       "before_mean_reward": sum(l["rewards"]) / len(l["rewards"]),
                       "after_mean_reward": sum(r["rewards"]) / len(r["rewards"]),
                       "before_mixed": 0 < sum(l["rewards"]) < len(l["rewards"]),
                       "after_mixed": 0 < sum(r["rewards"]) < len(r["rewards"])})
    return {"before": before["model"], "after": after["model"],
            "panel_sha256": before["panel_sha256"], "paired": paired}


def load_tasks():
    return {source: build_task(source, kind="rl")[0] for source in SOURCES}


def tokenizer_hash():
    root = Path(os.environ.get("NANOCHAT_BASE_DIR") or Path.home() / ".cache" / "nanochat")
    return hashlib.sha256((root / "tokenizer" / "tokenizer.pkl").read_bytes()).hexdigest()


def close_tasks(tasks):
    for task in tasks.values():
        if getattr(task, "_file", None) is not None:
            task._file.close()


def plan(args):
    signatures = verify_sources()
    tasks = load_tasks()
    try:
        panel = choose_panel(tasks, args.per_domain, args.seed)
    finally:
        close_tasks(tasks)
    document = {"kind": "training_only_rl_reward_panel", "seed": args.seed,
                "per_domain": args.per_domain, "sampling": SAMPLING,
                "fingerprints": signatures, "tokenizer_sha256": tokenizer_hash(),
                "problems": panel}
    write_new(args.output, json.dumps(document, indent=2) + "\n")
    print(json.dumps({"panel": args.output, "problems": len(panel), "fingerprints": signatures}))


def ordered_problems(panel, tasks):
    grouped = defaultdict(list)
    for entry in panel["problems"]:
        source, index = entry["source"], entry["index"]
        problem = rl.make_problem(source, index, tasks[source][index])
        if problem is None or problem["id"] != entry["id"]:
            raise ValueError(f"Panel problem changed: {entry['id']}")
        grouped[source].append(problem)
    code = [problem for pair in zip(grouped["tinygsm"], grouped["mbpp"]) for problem in pair]
    return grouped["gsm8k"], code


def run(args):
    panel = json.loads(Path(args.panel).read_text(encoding="utf-8"))
    if panel["kind"] != "training_only_rl_reward_panel" or panel["sampling"] != SAMPLING:
        raise ValueError("Panel sampling configuration differs from fixed RL implementation")
    if panel["fingerprints"] != verify_sources() or panel["tokenizer_sha256"] != tokenizer_hash():
        raise ValueError("RL data or tokenizer differs from the saved panel")
    info = checkpoint_preflight(args.model, args.expected_result, expected_parent=args.expected_parent,
                                expected_tokenizer_sha256=panel["tokenizer_sha256"])
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    device_type = args.device_type or autodetect_device_type()
    ddp, _, _, world_size, device = compute_init(device_type)
    if ddp or world_size != 1:
        compute_cleanup()
        raise ValueError("Run reward accessibility on one process/GPU")
    tasks = load_tasks()
    try:
        math_problems, code_problems = ordered_problems(panel, tasks)
        model, tokenizer, _ = load_model_spec(args.model, device, phase="eval")
        engine = Engine(model, tokenizer)
        rows, inference_flops, rl_token_equivalent = [], 0.0, 0
        special = {name: tokenizer.encode_special(f"<|{name}|>") for name in
                   ("assistant_end", "python_end", "output_start", "output_end")}
        with ThreadPoolExecutor(max_workers=8) as pool, torch.inference_mode():
            for domain_problems in (math_problems, code_problems):
                for offset in range(0, len(domain_problems), rl.PROBLEMS_PER_STEP):
                    batch = domain_problems[offset:offset + rl.PROBLEMS_PER_STEP]
                    if len(batch) != rl.PROBLEMS_PER_STEP:
                        raise ValueError("Panel contains an incomplete fixed RL rollout batch")
                    prompts = [tokenizer.render_for_completion(p["conversation"]) for p in batch]
                    completions, steps = engine.generate_multi(
                        prompts, num_samples=rl.NUM_SAMPLES, max_tokens=rl.MAX_NEW_TOKENS,
                        temperature=rl.TEMPERATURE, top_k=rl.TOP_K,
                        seeds=[rl.rollout_seed(p, 0) for p in batch])
                    for problem, prompt, cs, step_count in zip(batch, prompts, completions, steps):
                        texts = [tokenizer.decode(c) for c in cs]
                        rewards = list(pool.map(lambda text: rl.reward(problem, text), texts))
                        inference_flops += generation_flops(model, len(prompt), rl.NUM_SAMPLES, step_count)
                        rl_token_equivalent += sum(len(tokens) for tokens, _, _ in
                                                   rl.training_rows(prompt, cs, rewards, special))
                        if problem["source"] == "gsm8k":
                            extracted = sum(extract_math_answer(text) is not None for text in texts)
                            valid_code = 0
                        else:
                            programs = [extract_program(text) for text in texts]
                            extracted = sum(bool(program.strip()) for program in programs)
                            valid_code = 0
                            execution_success = 0
                            for program, reward in zip(programs, rewards):
                                if not program.strip():
                                    continue
                                try:
                                    ast.parse(program)
                                    valid_code += 1
                                except SyntaxError:
                                    continue
                                # Reward includes visible tests. This separate probe runs only
                                # top-level code in the same sandbox; it cannot establish
                                # that solution() succeeds or generalizes.
                                if reward or execute_code(program, timeout=rl.CODE_TIMEOUT,
                                                           maximum_memory_bytes=CODE_MEMORY_BYTES).success:
                                    execution_success += 1
                        rows.append({"id": problem["id"], "source": problem["source"],
                                     "rewards": rewards, "generated_tokens_total": sum(map(len, cs)),
                                     "extracted_count": extracted, "valid_code_count": valid_code,
                                     "execution_success_count": execution_success if problem["source"] != "gsm8k" else 0,
                                     "limit_reached_count": sum(len(c) >= rl.MAX_NEW_TOKENS for c in cs)})
        report = {"model": args.model, "checkpoint": info,
                  "panel_sha256": hashlib.sha256(Path(args.panel).read_bytes()).hexdigest(),
                  "sampling": SAMPLING, "groups": reward_statistics(rows),
                  "per_problem": rows, "inference_flops_analytical": inference_flops,
                  "rl_token_equivalent_no_update": rl_token_equivalent,
                  "limitations": ["Training problems only; no gradient or parameter update.",
                                  "Mixed groups indicate nonzero direct reward advantages, not useful gradients.",
                                  "Optimizer momentum or weight decay can move parameters in zero-advantage updates.",
                                  "Code execution success probes top-level code without the visible test; it does not guarantee a working solution().",
                                  "Fixed panel and rollout step-zero seeds do not measure generalization."]}
        write_new(args.output, json.dumps(report, indent=2) + "\n")
        print(json.dumps({"output": args.output, "problems": len(rows), "groups": report["groups"]}))
    finally:
        close_tasks(tasks)
        compute_cleanup()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("tokenizer-hash")
    p = sub.add_parser("plan")
    p.add_argument("--per-domain", type=int, default=32)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output", required=True)
    r = sub.add_parser("run")
    r.add_argument("--panel", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--expected-result", required=True)
    r.add_argument("--expected-parent", required=True)
    r.add_argument("--device-type", default="")
    r.add_argument("--output", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--before", required=True)
    c.add_argument("--after", required=True)
    c.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "tokenizer-hash":
        print(tokenizer_hash())
    elif args.command == "compare":
        result = compare_reports(json.loads(Path(args.before).read_text()),
                                 json.loads(Path(args.after).read_text()))
        write_new(args.output, json.dumps(result, indent=2) + "\n")
        print(json.dumps({"output": args.output, "paired_problems": len(result["paired"])}))
    else:
        (plan if args.command == "plan" else run)(args)


if __name__ == "__main__":
    main()
