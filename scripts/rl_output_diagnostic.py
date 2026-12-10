"""Read-only paired failure analysis with the official greedy solver.

`check` verifies a selected checkpoint and its official result ledger without loading weights.
`capture` uses scripts.evaluate.run_suite unchanged, but records the decoded completion before
the official solver extracts a number/program. `compare` joins two captures by problem ID.
No model is updated, and these diagnostic outputs are not official evaluation results.
"""

import argparse
import ast
import hashlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import re

import torch

from nanochat.checkpoint_manager import load_model_spec
from nanochat.common import autodetect_device_type, compute_cleanup, compute_init
from nanochat.compute import INFERENCE_TOKENS_PER_PROBLEM, budget_report
from nanochat.execution import execute_code
from nanochat.inference import MeteredLM, load_solver_class
from scripts.evaluate import OFFICIAL_CONFIG, SOLVER, run_suite, summarize, train_flops_of
from tasks.eval_suite import (CODE_MEMORY_BYTES, CODE_TIMEOUT_SECONDS, build_program,
                              extract_math_answer, extract_program, load_suite)


def checkpoint_preflight(spec, result_path=None, base_dir=None, expected_parent=None,
                         expected_tokenizer_sha256=None):
    """Require an exact step and compare its inherited ledger with the committed result."""
    parts = spec.split(":")
    if len(parts) != 3 or parts[0] not in ("base", "sft", "rl") or not parts[1] or not parts[2].isdigit():
        raise ValueError("Use an explicit source:tag:step model spec")
    source, tag, step_text = parts
    step = int(step_text)
    root = Path(base_dir or os.environ.get("NANOCHAT_BASE_DIR") or Path.home() / ".cache" / "nanochat")
    directory = root / {"base": "base_checkpoints", "sft": "chatsft_checkpoints", "rl": "chatrl_checkpoints"}[source] / tag
    model_path, meta_path = directory / f"model_{step:06d}.pt", directory / f"meta_{step:06d}.json"
    tokenizer_path = root / "tokenizer" / "tokenizer.pkl"
    for path in (model_path, meta_path, tokenizer_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required checkpoint or tokenizer file missing: {path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ledger = meta["compute_ledger"]
    if ledger["stages"][-1]["step"] != step:
        raise ValueError(f"Final ledger stage does not match requested step {step}")
    stage = ledger["stages"][-1]
    if stage.get("model_tag") != tag:
        raise ValueError("Final ledger stage model tag differs from checkpoint tag")
    if expected_parent is not None and stage.get("parent") != expected_parent:
        raise ValueError("Final ledger parent differs from expected lineage")
    tokenizer_sha256 = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    if expected_tokenizer_sha256 and tokenizer_sha256 != expected_tokenizer_sha256:
        raise ValueError("Tokenizer hash differs from the prepared-data census")
    if result_path:
        result = json.loads(Path(result_path).read_text(encoding="utf-8"))
        expected_result_model = f"{source}:{tag}:{step}" if source == "sft" else f"{source}:{tag}"
        if result["model"] != expected_result_model:
            raise ValueError("Official result model tag differs from requested checkpoint")
        if result["config"] != OFFICIAL_CONFIG or result["summary"]["num_problems"] != 638:
            raise ValueError("Expected result is not the official full greedy validation")
        if not math.isclose(ledger["train_flops"], result["budget"]["total_flops"], rel_tol=1e-8):
            raise ValueError("Checkpoint ledger differs from official result budget")
    return {"model": spec, "checkpoint": str(model_path), "metadata": str(meta_path),
            "parent": stage.get("parent"), "tokenizer_sha256": tokenizer_sha256,
            "train_flops": ledger["train_flops"], "budget_fraction": ledger["train_flops"] / 3e18}


def select_pilot(items, per_subset, seed=0):
    """Select identical, reproducible IDs within each of the four validation subsets."""
    groups = defaultdict(list)
    for item in items:
        groups[(item["family"], item["subset"])].append(item)
    if len(groups) != 4 or per_subset < 1:
        raise ValueError("Pilot requires all four subsets and a positive per-subset count")
    rng = random.Random(seed)
    selected = []
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda item: item["id"])
        if per_subset > len(group):
            raise ValueError(f"Pilot requests {per_subset} items from {key}, only {len(group)} exist")
        selected.extend(rng.sample(group, per_subset))
    return selected


class CapturingLM(MeteredLM):
    """Capture the exact decoded completion before Solver aggregates or extracts it."""

    def __init__(self, model, tokenizer):
        super().__init__(model, tokenizer)
        self.captures = {}
        self._tool_start = tokenizer.encode_special("<|python_start|>")
        self._tool_output = tokenizer.encode_special("<|output_start|>")

    def generate_many(self, prompts, keys, num_samples=1, max_tokens=256, **kwargs):
        if num_samples != 1:
            raise ValueError("Diagnostic requires the official single-sample configuration")
        outputs = super().generate_many(prompts, keys, num_samples=num_samples, max_tokens=max_tokens, **kwargs)
        for prompt, key, completions in zip(prompts, keys, outputs):
            ids = completions[0]
            limit = max(0, min(max_tokens, self.max_seq_len - len(prompt),
                               (INFERENCE_TOKENS_PER_PROBLEM - len(prompt)) // num_samples))
            self.captures[key] = {
                "raw_response": self.decode(ids), "prompt_tokens": len(prompt),
                "prompt_token_ids": list(prompt), "decoded_prompt": self.decode(prompt),
                "generated_tokens": len(ids), "generation_limit": limit,
                "termination": ("no_generation_capacity" if limit == 0 else
                                "limit_reached" if len(ids) >= limit else "terminal_before_limit"),
                "calculator_calls": ids.count(self._tool_start),
                "calculator_outputs": ids.count(self._tool_output),
            }
        return outputs


def diagnostic_flags(raw, family):
    flags = []
    if raw.count("```") % 2:
        flags.append("unterminated_code_fence")
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if any(n >= 3 for n in Counter(lines).values()):
        flags.append("repeated_line")
    if family == "math" and not re.search(r"####|answer is|\\boxed\{", raw, re.I):
        flags.append("noncanonical_math_answer_format")
    return flags


def classify(item, record, capture):
    """Classify observable failures; execute incorrect code only in the existing sandbox."""
    raw = capture["raw_response"]
    flags = diagnostic_flags(raw, item["family"])
    if record["over_allowance"]:
        category, execution = "over_allowance", None
    elif record["correct"]:
        category, execution = "correct", None
    elif item["family"] == "math":
        pred = extract_math_answer(raw)
        category = "no_numeric_answer" if pred is None else "wrong_numeric_answer"
        execution = None
    else:
        program = extract_program(raw)
        execution = None
        if not program.strip():
            category = "empty_program"
        else:
            try:
                ast.parse(program)
            except SyntaxError:
                category = "invalid_python_syntax"
            else:
                result = execute_code(build_program(item, program, item["test"]),
                                      timeout=CODE_TIMEOUT_SECONDS, maximum_memory_bytes=CODE_MEMORY_BYTES)
                execution = {"success": result.success, "timeout": result.timeout,
                             "memory_exceeded": result.memory_exceeded,
                             "error_type": (result.error or "").split(":", 1)[0] or None}
                if result.success:
                    category = "score_execution_disagreement"
                elif result.timeout:
                    category = "execution_timeout"
                elif result.memory_exceeded:
                    category = "memory_exceeded"
                elif result.error and result.error.startswith("AssertionError"):
                    category = "failed_tests"
                else:
                    category = "runtime_or_import_error"
    if capture["termination"] == "limit_reached":
        flags.append("generation_limit_reached")
    return {**record, **capture, "failure_category": category, "format_flags": flags,
            "execution_outcome": execution}


def compare_records(before, after):
    """Paired transitions on identical problem IDs; never compare aggregate scores alone."""
    left, right = {r["id"]: r for r in before}, {r["id"]: r for r in after}
    if len(left) != len(before) or len(right) != len(after) or left.keys() != right.keys():
        raise ValueError("Captures must contain the same unique problem IDs")
    by_subset = defaultdict(Counter)
    flips = []
    for item_id in sorted(left):
        a, b = left[item_id], right[item_id]
        if (a["family"], a["subset"]) != (b["family"], b["subset"]):
            raise ValueError(f"Subset changed for {item_id}")
        transition = ("correct_to_incorrect" if a["correct"] and not b["correct"] else
                      "incorrect_to_correct" if not a["correct"] and b["correct"] else
                      "correct_both" if a["correct"] else "incorrect_both")
        key = f"{a['family']}/{a['subset']}"
        by_subset[key][transition] += 1
        if transition in ("correct_to_incorrect", "incorrect_to_correct"):
            flips.append({"id": item_id, "subset": key, "transition": transition,
                          "before_failure": a["failure_category"], "after_failure": b["failure_category"]})
    return {"num_problems": len(left), "by_subset": {k: dict(v) for k, v in sorted(by_subset.items())},
            "flips": flips}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_new(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        f.write(content)


def capture_command(args):
    info = checkpoint_preflight(args.model, args.expected_result,
                                expected_parent=args.expected_parent,
                                expected_tokenizer_sha256=args.expected_tokenizer_sha256)
    records_path = Path(str(args.output_prefix) + ".records.jsonl")
    summary_path = Path(str(args.output_prefix) + ".summary.json")
    if records_path.exists() or summary_path.exists():
        raise FileExistsError("Diagnostic output already exists; choose a new prefix")
    device_type = args.device_type or autodetect_device_type()
    ddp, rank, _, world_size, device = compute_init(device_type)
    if ddp or world_size != 1:
        compute_cleanup()
        raise ValueError("Run this diagnostic on one process/GPU")
    try:
        model, tokenizer, meta = load_model_spec(args.model, device, phase="eval")
        lm = CapturingLM(model, tokenizer)
        solver = load_solver_class(SOLVER)({"policy": lm}, OFFICIAL_CONFIG)
        items = load_suite(args.suite)
        if args.pilot_per_subset:
            items = select_pilot(items, args.pilot_per_subset, args.pilot_seed)
        elif 0 < args.max_problems < len(items):
            items = random.Random(0).sample(items, args.max_problems)
        item_ids_sha256 = hashlib.sha256("\n".join(sorted(item["id"] for item in items)).encode()).hexdigest()
        with torch.inference_mode():
            records = run_suite({"policy": lm}, solver, items, batch_size=args.batch_size)
        if set(lm.captures) != {item["id"] for item in items}:
            raise RuntimeError("Raw capture did not cover every evaluated problem")
        by_id = {item["id"]: item for item in items}
        with ThreadPoolExecutor(max_workers=8) as pool:
            detailed = list(pool.map(lambda r: classify(by_id[r["id"]], r, lm.captures[r["id"]]), records))
        summary = summarize(records)
        categories = defaultdict(Counter)
        for row in detailed:
            categories[f"{row['family']}/{row['subset']}"][row["failure_category"]] += 1
        diagnostic = {"model": args.model, "suite": args.suite,
                      "config": OFFICIAL_CONFIG, "checkpoint": info,
                      "item_ids_sha256": item_ids_sha256,
                      "pilot_per_subset": args.pilot_per_subset, "pilot_seed": args.pilot_seed,
                      "official_scoring_summary": summary,
                      "budget": budget_report(train_flops_of([meta]), 0.0),
                      "failure_categories": {k: dict(v) for k, v in sorted(categories.items())},
                      "limitations": ["Diagnostic classification is not an official score.",
                                      "Generated-token counts exclude terminal tokens; inference-token counts include prompts.",
                                      "Code failures are re-executed in the existing sandbox for diagnostic categories.",
                                      "Assertion failures may arise in model code or tests; calculator counts are token markers."]}
        if args.max_problems < 0 and not args.pilot_per_subset:
            reference = json.loads(Path(args.expected_result).read_text(encoding="utf-8"))
            diagnostic["committed_reference_score"] = reference["summary"]["final_score"]
            diagnostic["score_delta_vs_reference"] = summary["final_score"] - reference["summary"]["final_score"]
        write_new(records_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in detailed))
        write_new(summary_path, json.dumps(diagnostic, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps({"records": str(records_path), "summary": str(summary_path),
                          "num_problems": len(detailed), "score": summary["final_score"]}))
    finally:
        compute_cleanup()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="validate exact checkpoint step and result ledger")
    check.add_argument("--model", required=True, help="source:tag:step")
    check.add_argument("--expected-result", help="committed official result JSON")
    check.add_argument("--expected-parent")
    check.add_argument("--expected-tokenizer-sha256")
    capture = sub.add_parser("capture", help="save raw greedy responses before solver normalization")
    capture.add_argument("--model", required=True, help="source:tag:step")
    capture.add_argument("--expected-result", required=True, help="committed official result JSON")
    capture.add_argument("--expected-parent", required=True)
    capture.add_argument("--expected-tokenizer-sha256", required=True)
    capture.add_argument("--suite", default="data/val")
    capture.add_argument("--max-problems", type=int, default=-1)
    capture.add_argument("--pilot-per-subset", type=int, default=0)
    capture.add_argument("--pilot-seed", type=int, default=0)
    capture.add_argument("--batch-size", type=int, default=256)
    capture.add_argument("--device-type", default="")
    capture.add_argument("--output-prefix", required=True)
    compare = sub.add_parser("compare", help="paired transitions between two captured JSONLs")
    compare.add_argument("--before", required=True)
    compare.add_argument("--after", required=True)
    compare.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "check":
        print(json.dumps(checkpoint_preflight(args.model, args.expected_result,
                                             expected_parent=args.expected_parent,
                                             expected_tokenizer_sha256=args.expected_tokenizer_sha256), indent=2))
    elif args.command == "capture":
        if args.batch_size < 2:
            parser.error("capture requires batch-size >= 2 for keyed raw-output capture")
        if args.pilot_per_subset and args.max_problems > 0:
            parser.error("Choose either --pilot-per-subset or --max-problems")
        capture_command(args)
    else:
        result = compare_records(read_jsonl(args.before), read_jsonl(args.after))
        write_new(args.output, json.dumps(result, indent=2) + "\n")
        print(json.dumps({"output": args.output, "num_problems": result["num_problems"]}))


if __name__ == "__main__":
    main()
