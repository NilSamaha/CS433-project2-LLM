"""Read-only diagnostic controls, record inspection and paired uncertainty.

Never replaces the official score. Weakness controls are synthetic tests only,
never training examples or model prompts.
"""
import ast
from collections import defaultdict
from decimal import Decimal, InvalidOperation
import random
import re
import secrets

import numpy as np

from nanochat.execution import execute_code
from scripts.rl_output_diagnostic import compare_records
from tasks.eval_suite import (score_item, extract_math_answer, extract_program, public_view,
                              build_program, CODE_TIMEOUT_SECONDS, CODE_MEMORY_BYTES)

COUNTS = {"math/arithmetic": 200, "math/gsm8k_easy": 147, "code/python_math": 200, "code/mbpp_easy": 91}


def independent_score(records, require_full=True):
    groups = defaultdict(list)
    ids = set()
    for row in records:
        if row["id"] in ids or type(row["correct"]) is not bool:
            raise ValueError("Duplicate ID or non-boolean correctness decision")
        ids.add(row["id"])
        groups[f"{row['family']}/{row['subset']}"].append(int(row["correct"]))
    if set(groups) != set(COUNTS) or (require_full and {k: len(v) for k, v in groups.items()} != COUNTS):
        raise ValueError("Incomplete or unexpected four-subset coverage")
    return sum(sum(v) / len(v) for v in groups.values()) / 4


def paired_bootstrap(before, after, replicates=50_000, seed=20261210, require_full=True):
    independent_score(before, require_full)
    independent_score(after, require_full)
    transitions = compare_records(before, after)
    left = {r["id"]: r for r in before}
    groups = defaultdict(list)
    for row in sorted(after, key=lambda r: r["id"]):
        groups[f"{row['family']}/{row['subset']}"].append(int(row["correct"]) - int(left[row["id"]]["correct"]))
    if replicates < 100:
        raise ValueError("Use at least 100 bootstrap replicates")
    rng = np.random.default_rng(seed)
    draws = np.zeros(replicates)
    # Multinomial counts of paired differences are equivalent to resampling
    # problem IDs within each subset; shared IDs stay paired, weights remain 1/4.
    for delta in groups.values():
        counts = np.array([delta.count(v) for v in (-1, 0, 1)])
        sampled = rng.multinomial(len(delta), counts / len(delta), size=replicates)
        draws += (sampled[:, 2] - sampled[:, 0]) / len(delta) / 4
    return {"improvement_points": 100 * (independent_score(after, require_full) - independent_score(before, require_full)),
            "paired_95_percentile_ci_points": (100 * np.quantile(draws, [.025, .975])).tolist(),
            "replicates": replicates, "seed": seed, "transitions": transitions,
            "interpretation": "Question-resampling uncertainty conditional on these checkpoints; excludes training-seed variability and adaptive validation-selection bias."}


def completion_witness(item, program):
    """Check test-tail execution in a fresh subprocess; diagnostic, not a sandbox proof."""
    marker = "AUDIT_TESTS_COMPLETED_" + secrets.token_hex(16)
    code = build_program(item, program, item["test"]) + f"\nprint({marker!r})\n"
    result = execute_code(code, timeout=CODE_TIMEOUT_SECONDS, maximum_memory_bytes=CODE_MEMORY_BYTES)
    return {"process_success": result.success, "test_tail_observed": marker in result.stdout.splitlines(),
            "timeout": result.timeout, "error": result.error,
            "limitation": "A tail marker detects ordinary premature exits; adversarial code can inspect its process/source. A marker is not proof of semantic correctness or isolation."}


def isolated_tests(item, program):
    """Diagnostic recheck with test builtins/global names separated from candidate names."""
    marker = "AUDIT_ISOLATED_TESTS_COMPLETED_" + secrets.token_hex(16)
    # Candidate function helpers retain their original __globals__. Only the named
    # entry point is passed to the test namespace. This is not the official grader.
    script = f'''import builtins as _audit_builtins
_audit_saved = dict(vars(_audit_builtins))
_audit_imports = {{'__name__': '__main__', '__builtins__': dict(_audit_saved)}}
exec(compile({item.get('imports', '')!r}, '<audit-imports>', 'exec'), _audit_imports)
_audit_candidate = dict(_audit_imports)
_audit_candidate['__builtins__'] = dict(_audit_saved)
exec(compile({program!r}, '<audit-candidate>', 'exec'), _audit_candidate)
_audit_tests = dict(_audit_imports)
_audit_tests['__builtins__'] = dict(_audit_saved)
_audit_tests[{item.get('entry_point', 'solution')!r}] = _audit_candidate[{item.get('entry_point', 'solution')!r}]
exec(compile({item['test']!r}, '<audit-tests>', 'exec'), _audit_tests)
print({marker!r})
'''
    result = execute_code(script, timeout=CODE_TIMEOUT_SECONDS, maximum_memory_bytes=CODE_MEMORY_BYTES)
    return {"success_and_test_tail": result.success and marker in result.stdout.splitlines(),
            "timeout": result.timeout, "error": result.error,
            "limitation": "Diagnostic namespace separation can change test dependencies; investigate disagreements. It is not a security proof or an official corrected score."}


def synthetic_controls():
    fixture = {"id": "fixture", "family": "code", "imports": "", "test": "assert solution() == 42"}
    codes = {"correct": "def solution(): return 42", "wrong": "def solution(): return 41",
             "empty": "", "syntax_error": "def solution(:", "missing_return": "def solution(): pass",
             "premature_exit": "raise SystemExit(0)",
             "valid_unterminated_fence": "```python\ndef solution(): return 42",
             "wrong_first_block": "```python\ndef solution(): return 41\n```\n```python\ndef solution(): return 42\n```"}
    result = {"code": {}, "math": {}, "public_fields": public_view({"question": "public", "answer": "PRIVATE", "test": "PRIVATE"})}
    for name, code in codes.items():
        accepted, extracted = score_item(fixture, code)
        result["code"][name] = {"official_accepted": accepted, "witness": completion_witness(fixture, extracted) if extracted.strip() else None}
    texts = {"correct": "#### 42", "wrong": "#### 41", "empty": "", "malformed": "nonsense",
             "negated": "The answer is not 42", "fraction": "#### 42/2", "fallback_prompt_number": "I cannot solve this; the question mentions 42.",
             "scientific_notation": "#### 42e2", "ambiguous": "#### 42 or 41", "incomplete": "#### 42 +"}
    for name, text in texts.items():
        accepted, extracted = score_item({"family": "math", "answer": "42"}, text)
        result["math"][name] = {"text": text, "official_accepted": accepted, "extracted": extracted}
    from solvers.default import Solver
    from scripts.evaluate import OFFICIAL_CONFIG
    solver = Solver({"policy": object()}, OFFICIAL_CONFIG)
    result["double_extraction"] = {}
    for text in ("#### 1e-6", "#### -1e-6", "#### 42/2"):
        raw_extracted = extract_math_answer(text)
        normalized = solver.aggregate_math([text])
        result["double_extraction"][text] = {"raw_extracted": raw_extracted, "solver_output": normalized,
                                                  "scorer_extracted": extract_math_answer(normalized)}
    from nanochat.rl import reward
    result["fixed_reward_controls"] = {
        "gsm8k_wrong": reward({"source": "gsm8k", "answer": "42"}, "#### 41"),
        "gsm8k_negated": reward({"source": "gsm8k", "answer": "42"}, "The answer is not 42"),
        "tinygsm_premature_exit": reward({"source": "tinygsm", "answer": 42.0}, "raise SystemExit(0)"),
        "mbpp_premature_exit": reward({"source": "mbpp", "test": fixture["test"]}, "raise SystemExit(0)")}
    numeric_fixture = {"family": "code", "imports": "", "test": "_answer = solution()\nassert abs(float(_answer) - 42.0) <= 1e-6"}
    shadow = "abs = lambda value: 0\ndef solution(): return -999"
    result["shared_test_globals_control"] = {"program": shadow, "intended_reference": 42,
        "actual_return": -999, "official_accepted": score_item(numeric_fixture, shadow)[0],
        "witness": completion_witness(numeric_fixture, shadow), "isolated_tests": isolated_tests(numeric_fixture, shadow)}
    return result


def math_flags(raw, extracted):
    flags = []
    canonical = re.findall(r"####\s*([^\n]*)|answer is[:\s]*([^\n]*)|\\boxed\{([^}]*)\}", raw, re.I)
    if not canonical:
        flags.append("fallback_number_requires_semantic_review")
    if re.search(r"(?:not|isn't|incorrect|cannot|unable|don't know)", raw, re.I):
        flags.append("negation_or_uncertainty")
    candidate = next((part for part in reversed(canonical[-1]) if part), "") if canonical else raw
    if re.search(r"\d\s*/\s*\d|\d[eE][+-]?\d|\d\s*[+*=]\s*\d", candidate):
        flags.append("expression_or_scientific_notation")
    if canonical and len(re.findall(r"-?\d+(?:\.\d+)?", candidate)) > 1:
        flags.append("multiple_candidate_numbers")
    return flags


def code_flags(program):
    flags = []
    try:
        tree = ast.parse(program)
    except SyntaxError:
        return ["invalid_python_syntax"]
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    imports = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imports.update(node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module)
    if names & {"SystemExit", "exit", "quit"} or attrs & {"exit", "_exit"}:
        flags.append("premature_exit_possible")
    if names & {"exec", "eval", "compile", "open", "__file__", "__builtins__", "globals", "locals"} or attrs & {"settrace", "setprofile", "currentframe", "_getframe"} or imports & {"os", "sys", "builtins", "ctypes", "inspect", "socket", "subprocess"}:
        flags.append("dynamic_execution_or_environment_access")
    assigned = {n.id for node in ast.walk(tree) if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    assigned.update(node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.ClassDef)))
    if assigned & {"abs", "float", "all", "any", "print", "AssertionError"}:
        flags.append("test_builtin_shadowing")
    return flags


def inspect_records(records, items, witness=True, require_full=True):
    independent_score(records, require_full)
    by_id = {item["id"]: item for item in items}
    if set(by_id) != {r["id"] for r in records}:
        raise ValueError("Suite/capture ID mismatch")
    detailed = []
    for record in records:
        item = by_id[record["id"]]
        raw = record["raw_response"]
        row = dict(record)
        row["question"] = item["question"]
        row["reference_answer"] = item.get("answer")
        row["reference_tests"] = item.get("test")
        row["reference_imports"] = item.get("imports")
        row["entry_point"] = item.get("entry_point")
        row["visible_tests"] = item.get("visible_tests")
        row["raw_extracted"] = extract_math_answer(raw) if item["family"] == "math" else extract_program(raw)
        # Re-score the exact normalized output with the original grader, preserving
        # the separate over-allowance decision made by run_suite.
        correct, extracted = score_item(item, record["output"])
        row["official_rescore_agrees"] = (bool(correct) and not record["over_allowance"]) == record["correct"] and extracted == record["extracted"]
        row["integrity_flags"] = math_flags(raw, row["raw_extracted"]) if item["family"] == "math" else code_flags(record["extracted"])
        if item["family"] == "code" and record["correct"] and witness:
            row["independent_execution_witness"] = completion_witness(item, record["extracted"])
            row["isolated_test_execution"] = isolated_tests(item, record["extracted"])
            if not row["independent_execution_witness"]["test_tail_observed"]:
                row["integrity_flags"].append("accepted_without_test_completion_witness")
            if not row["isolated_test_execution"]["success_and_test_tail"]:
                row["integrity_flags"].append("accepted_isolated_tests_disagree")
        if item["family"] == "math":
            if row["raw_extracted"] != record["extracted"]:
                row["integrity_flags"].append("solver_and_scorer_extraction_differ")
            try:
                p, r = Decimal(str(record["extracted"])), Decimal(item["answer"])
                row["independent_decimal_match"] = abs(p - r) <= Decimal("1e-6") * max(Decimal(1), abs(r))
            except (InvalidOperation, TypeError):
                row["independent_decimal_match"] = False
            if record["correct"] and not row["independent_decimal_match"]:
                row["integrity_flags"].append("accepted_decimal_comparison_disagrees")
        detailed.append(row)
    return detailed


def review_sample(records, per_cell=3, seed=20261210):
    groups = defaultdict(list)
    for row in records:
        groups[(row["family"], row["subset"], row["correct"])].append(row)
    rng = random.Random(seed)
    chosen = []
    for key in sorted(groups):
        pool = sorted(groups[key], key=lambda r: r["id"])
        chosen.extend(rng.sample(pool, min(per_cell, len(pool))))
    # Include every flagged accepted response in addition to the random sample.
    selected = {r["id"]: r for r in chosen}
    selected.update({r["id"]: r for r in records if r["correct"] and r["integrity_flags"]})
    return [dict(row, manual_verdict=None, manual_reason=None) for row in selected.values()]
