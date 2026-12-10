"""Audit fixtures only: no model training, downloads, or checkpoint generation."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.evaluation_integrity import (independent_score, paired_bootstrap, synthetic_controls,
                                         code_flags, math_flags, inspect_records, review_sample)
from tasks.eval_suite import public_view
from tasks.eval_suite import score_item
from scripts.exp86_audit import provenance

ROOT = Path(__file__).resolve().parents[1]


class IntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.controls = synthetic_controls()

    def test_real_official_positive_negative_and_known_premature_exit(self):
        cases = self.controls["code"]
        self.assertTrue(cases["correct"]["official_accepted"])
        self.assertTrue(cases["correct"]["witness"]["test_tail_observed"])
        for name in ("wrong", "empty", "syntax_error", "missing_return"):
            self.assertFalse(cases[name]["official_accepted"])
        # This is an observed weakness of the unchanged original, not desired grading.
        self.assertTrue(cases["premature_exit"]["official_accepted"])
        self.assertFalse(cases["premature_exit"]["witness"]["test_tail_observed"])
        self.assertTrue(self.controls["shared_test_globals_control"]["official_accepted"])
        self.assertTrue(self.controls["shared_test_globals_control"]["witness"]["test_tail_observed"])
        self.assertFalse(self.controls["shared_test_globals_control"]["isolated_tests"]["success_and_test_tail"])
        self.assertIn("test_builtin_shadowing", code_flags(self.controls["shared_test_globals_control"]["program"]))

    def test_math_negative_controls_and_ambiguous_acceptance_are_distinct(self):
        cases = self.controls["math"]
        self.assertTrue(cases["correct"]["official_accepted"])
        for name in ("wrong", "empty", "malformed"):
            self.assertFalse(cases[name]["official_accepted"])
        for name in ("negated", "fraction", "fallback_prompt_number", "scientific_notation"):
            self.assertTrue(cases[name]["official_accepted"])
        self.assertIn("expression_or_scientific_notation", math_flags("#### 42/2", "42"))
        self.assertIn("premature_exit_possible", code_flags("raise SystemExit(0)"))
        self.assertEqual(self.controls["fixed_reward_controls"]["gsm8k_wrong"], 0)
        self.assertEqual(self.controls["fixed_reward_controls"]["gsm8k_negated"], 1)
        self.assertEqual(self.controls["fixed_reward_controls"]["tinygsm_premature_exit"], 1)
        self.assertEqual(self.controls["fixed_reward_controls"]["mbpp_premature_exit"], 1)

    def records(self):
        return [{"id": f"{fam}/{sub}/{i}", "family": fam, "subset": sub, "correct": i % 2 == 0,
                 "failure_category": "fixture"}
                for fam, sub, n in (("math", "arithmetic", 5), ("math", "gsm8k_easy", 3),
                                    ("code", "python_math", 2), ("code", "mbpp_easy", 1)) for i in range(n)]

    def test_independent_metric_uses_equal_subsets_not_pooled_accuracy(self):
        rows = self.records()
        expected = (.6 + 2 / 3 + .5 + 1) / 4
        self.assertAlmostEqual(independent_score(rows, False), expected)
        self.assertNotAlmostEqual(expected, sum(r["correct"] for r in rows) / len(rows))
        with self.assertRaises(ValueError):
            independent_score(rows)
        with self.assertRaises(ValueError):
            independent_score(rows + [rows[0]], False)

    def test_paired_bootstrap_preserves_pairing_and_subset_weights(self):
        before = self.records()
        same = paired_bootstrap(before, before, replicates=500, require_full=False)
        self.assertEqual(same["paired_95_percentile_ci_points"], [0, 0])
        after = [{**r, "correct": True} for r in before]
        got = paired_bootstrap(before, after, replicates=5000, require_full=False)
        self.assertAlmostEqual(got["improvement_points"], 100 * (1 - independent_score(before, False)))
        self.assertGreaterEqual(got["paired_95_percentile_ci_points"][0], 0)
        with self.assertRaises(ValueError):
            paired_bootstrap(before, after[:-1], require_full=False)

    def test_private_fields_and_representative_review_selection(self):
        self.assertNotIn("answer", public_view({"answer": "secret", "question": "public"}))
        self.assertNotIn("test", public_view({"test": "secret", "visible_tests": ["allowed"]}))
        rows = [{**r, "integrity_flags": []} for r in self.records()]
        chosen = review_sample(rows, per_cell=1)
        cells = {(r["family"], r["subset"], r["correct"]) for r in chosen}
        self.assertEqual(cells, {(r["family"], r["subset"], r["correct"]) for r in rows})
        self.assertEqual([r["id"] for r in chosen], [r["id"] for r in review_sample(rows, per_cell=1)])

    def test_enrichment_keeps_references_and_flags_accepted_exit_without_changing_score(self):
        items = [
            {"id": "a", "family": "math", "subset": "arithmetic", "question": "fixture", "answer": "42"},
            {"id": "g", "family": "math", "subset": "gsm8k_easy", "question": "fixture", "answer": "42"},
            {"id": "p", "family": "code", "subset": "python_math", "question": "fixture", "imports": "", "test": "assert solution() == 42"},
            {"id": "m", "family": "code", "subset": "mbpp_easy", "question": "fixture", "imports": "", "test": "assert f() == 42"}]
        outputs = ["#### 42", "#### 41", "raise SystemExit(0)", "def f(): return 0"]
        records = []
        for item, output in zip(items, outputs):
            correct, extracted = score_item(item, output)
            records.append({"id": item["id"], "family": item["family"], "subset": item["subset"],
                            "correct": correct, "over_allowance": False, "output": output,
                            "extracted": extracted, "raw_response": output})
        rows = inspect_records(records, items, require_full=False)
        self.assertEqual(independent_score(rows, False), independent_score(records, False))
        self.assertEqual(rows[0]["reference_answer"], "42")
        self.assertEqual(rows[2]["reference_tests"], "assert solution() == 42")
        self.assertIn("accepted_without_test_completion_witness", rows[2]["integrity_flags"])
        self.assertTrue(all(r["official_rescore_agrees"] for r in rows))

    def test_provenance_compares_original_protected_content_and_runtime_imports(self):
        info = provenance()
        self.assertTrue(all(v["course_sha256"] == v["runtime_sha256"] for v in info["protected_files"].values()))
        from scripts import exp86_audit
        actual = exp86_audit.sha256_file
        with patch.object(exp86_audit, "sha256_file", side_effect=lambda p: "wrong" if str(p).endswith("eval_suite.py") else actual(p)):
            with self.assertRaisesRegex(ValueError, "Protected file differs"):
                provenance()

    def test_spooled_diagnostic_wrappers_do_not_train(self):
        with tempfile.TemporaryDirectory() as temporary:
            for kind in ("cpu", "gpu"):
                path = Path(temporary) / f"slurm-{kind}"
                source = ROOT / f"runs/audit_exp86_{kind}.sh"
                shutil.copyfile(source, path)
                env = dict(os.environ, SLURM_SUBMIT_DIR=str(ROOT), AUDIT86_PATH_CHECK_ONLY="1")
                got = subprocess.run(["bash", str(path)], env=env, capture_output=True, text=True)
                self.assertEqual(got.returncode, 0, got.stderr)
                self.assertEqual(got.stdout.strip(), str(ROOT))
                self.assertNotIn("-m scripts.chat_rl", source.read_text())
                self.assertNotIn("-m scripts.chat_sft", source.read_text())


if __name__ == "__main__":
    unittest.main()
