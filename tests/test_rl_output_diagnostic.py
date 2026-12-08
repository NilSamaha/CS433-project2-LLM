"""Small fixtures for the read-only RL output diagnostic; no model or dataset download."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from nanochat.execution import ExecutionResult
from nanochat.inference import MeteredLM
from scripts.evaluate import OFFICIAL_CONFIG, run_suite
from scripts.rl_output_diagnostic import (CapturingLM, checkpoint_preflight, classify,
                                          compare_records, select_pilot, write_new)
from solvers.default import Solver


class DiagnosticTests(unittest.TestCase):
    def test_preflight_requires_exact_step_and_matching_ledger(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "chatrl_checkpoints" / "test"
            checkpoint.mkdir(parents=True)
            (checkpoint / "model_000007.pt").write_bytes(b"fixture")
            (checkpoint / "meta_000007.json").write_text(json.dumps({
                "compute_ledger": {"train_flops": 1e12, "stages": [{"step": 7,
                    "model_tag": "test", "parent": "sft:parent:85"}]}}))
            (root / "tokenizer").mkdir()
            (root / "tokenizer" / "tokenizer.pkl").write_bytes(b"fixture")
            result = root / "result.json"
            result.write_text(json.dumps({"model": "rl:test", "config": OFFICIAL_CONFIG,
                                          "summary": {"num_problems": 638},
                                          "budget": {"total_flops": 1e12}}))
            self.assertEqual(checkpoint_preflight("rl:test:7", result, root,
                             expected_parent="sft:parent:85")["train_flops"], 1e12)
            with self.assertRaises(FileNotFoundError):
                checkpoint_preflight("rl:test:8", result, root)
            with self.assertRaises(ValueError):
                checkpoint_preflight("rl:test", result, root)
            result.write_text(json.dumps({"model": "rl:test", "config": OFFICIAL_CONFIG,
                                          "summary": {"num_problems": 638},
                                          "budget": {"total_flops": 2e12}}))
            with self.assertRaises(ValueError):
                checkpoint_preflight("rl:test:7", result, root)
            with self.assertRaises(ValueError):
                checkpoint_preflight("rl:test:7", base_dir=root, expected_parent="sft:wrong:85")

    def test_stratified_pilot_is_reproducible(self):
        items = [{"id": f"{family}/{subset}/{i}", "family": family, "subset": subset}
                 for family, subsets in (("math", ("arithmetic", "gsm8k_easy")),
                                         ("code", ("mbpp_easy", "python_math")))
                 for subset in subsets for i in range(10)]
        first = select_pilot(items, 3, seed=7)
        second = select_pilot(list(reversed(items)), 3, seed=7)
        self.assertEqual([x["id"] for x in first], [x["id"] for x in second])
        self.assertEqual(len(first), 12)
        self.assertEqual(len({(x["family"], x["subset"]) for x in first}), 4)

    def test_sft_result_identity_includes_explicit_step(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "chatsft_checkpoints" / "short"
            checkpoint.mkdir(parents=True)
            (checkpoint / "model_000025.pt").write_bytes(b"fixture")
            (checkpoint / "meta_000025.json").write_text(json.dumps({
                "compute_ledger": {"train_flops": 2e12, "stages": [{"step": 25,
                    "model_tag": "short", "parent": "base:parent:5040"}]}}))
            (root / "tokenizer").mkdir()
            (root / "tokenizer" / "tokenizer.pkl").write_bytes(b"fixture")
            result = root / "result.json"
            result.write_text(json.dumps({"model": "sft:short:25", "config": OFFICIAL_CONFIG,
                                          "summary": {"num_problems": 638},
                                          "budget": {"total_flops": 2e12}}))
            self.assertEqual(checkpoint_preflight("sft:short:25", result, root,
                             expected_parent="base:parent:5040")["train_flops"], 2e12)

    def test_capture_is_before_solver_extraction(self):
        lm = CapturingLM.__new__(CapturingLM)
        lm.captures = {}
        lm.max_seq_len = 100
        lm._tool_start = 90
        lm._tool_output = 91
        lm.decode = lambda ids: f"raw:{ids}"
        with patch.object(MeteredLM, "generate_many", return_value=[[[90, 91]]]):
            got = lm.generate_many([[1] * 10], ["p1"], max_tokens=3)
        self.assertEqual(got, [[[90, 91]]])
        self.assertEqual(lm.captures["p1"]["raw_response"], "raw:[90, 91]")
        self.assertEqual(lm.captures["p1"]["termination"], "terminal_before_limit")
        self.assertEqual(lm.captures["p1"]["calculator_outputs"], 1)

    def test_official_solver_keeps_score_while_raw_response_is_captured(self):
        lm = CapturingLM.__new__(CapturingLM)
        lm.captures = {}
        lm.max_seq_len = 1024
        lm._tool_start = 90
        lm._tool_output = 91
        lm.decode = lambda ids: "Reasoning before final answer. #### 42"
        lm.render_chat = lambda question: [1, 2, 3]
        lm.reset()
        item = {"id": "arithmetic/fixture", "family": "math", "subset": "arithmetic",
                "question": "What is the answer?", "answer": "42"}
        with patch.object(MeteredLM, "generate_many", return_value=[[[10, 11]]]):
            records = run_suite({"policy": lm}, Solver({"policy": lm}, OFFICIAL_CONFIG), [item], batch_size=2)
        self.assertTrue(records[0]["correct"])
        self.assertEqual(records[0]["output"], "#### 42")
        self.assertEqual(lm.captures[item["id"]]["raw_response"], "Reasoning before final answer. #### 42")

    def test_math_and_code_failure_categories(self):
        capture = {"raw_response": "No number here", "termination": "terminal_before_limit"}
        record = {"correct": False, "over_allowance": False}
        item = {"family": "math", "answer": "42"}
        self.assertEqual(classify(item, record, capture)["failure_category"], "no_numeric_answer")
        capture["raw_response"] = "#### 41"
        self.assertEqual(classify(item, record, capture)["failure_category"], "wrong_numeric_answer")
        item = {"family": "code", "test": "assert f() == 2", "imports": ""}
        capture["raw_response"] = "def f(:\n pass"
        self.assertEqual(classify(item, record, capture)["failure_category"], "invalid_python_syntax")
        capture["raw_response"] = "def f(): return 1"
        with patch("scripts.rl_output_diagnostic.execute_code", return_value=ExecutionResult(
                False, "", "", error="AssertionError")):
            self.assertEqual(classify(item, record, capture)["failure_category"], "failed_tests")
        with patch("scripts.rl_output_diagnostic.execute_code", return_value=ExecutionResult(
                False, "", "", error="NameError: missing")):
            self.assertEqual(classify(item, record, capture)["failure_category"], "runtime_or_import_error")

    def test_paired_transitions_and_overwrite_guard(self):
        a = [{"id": "a", "family": "math", "subset": "arithmetic", "correct": True,
              "failure_category": "correct"},
             {"id": "b", "family": "code", "subset": "mbpp_easy", "correct": False,
              "failure_category": "invalid_python_syntax"}]
        b = [{**a[0], "correct": False, "failure_category": "wrong_numeric_answer"},
             {**a[1], "correct": True, "failure_category": "correct"}]
        result = compare_records(a, b)
        self.assertEqual(result["by_subset"]["math/arithmetic"]["correct_to_incorrect"], 1)
        self.assertEqual(result["by_subset"]["code/mbpp_easy"]["incorrect_to_correct"], 1)
        with self.assertRaises(ValueError):
            compare_records(a, b[:1])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.json"
            write_new(path, "first")
            with self.assertRaises(FileExistsError):
                write_new(path, "second")
            self.assertEqual(path.read_text(), "first")


if __name__ == "__main__":
    unittest.main()
