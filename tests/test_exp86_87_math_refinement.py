"""Isolated CPU fixtures for parent resolution, ancestry, startup and reporting."""
import copy
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import exp86_87_math_refinement as ref

ROOT = Path(__file__).resolve().parents[1]
CONFIG = {"n_layer": 12, "n_embd": 768, "sequence_len": 1024, "n_head": 6, "window_pattern": "L"}


def report(score, total):
    return {"summary": {"final_score": score, "subsets": {k: {"n": n, "accuracy": score} for k, n in ref.SUBSETS.items()}},
            "budget": {"pretrain_flops": 2e18, "sft_flops": 1e16, "rl_flops": total - 2.01e18,
                       "total_flops": total, "fraction_of_budget": total / 3e18}}


class RefinementTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.math = {"model_config": CONFIG, "compute_ledger": {"stages": [
            {"uid": "base", "flops": 2e18}, {"uid": "sft", "flops": 1e16},
            {"uid": ref.PARENT_UID, "flops": ref.PARENT_COST - 2.01e18,
             "model_tag": ref.PARENT, "stage": "rl", "step": 772,
             "data": {"rl": {"gsm8k": "gsm"}}}], "train_flops": ref.PARENT_COST}}
        self.write(ref.PARENT, 772, self.math)

    def write(self, tag, step, meta):
        folder = self.root / "chatrl_checkpoints" / tag
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"model_{step:06d}.pt").write_bytes(b"fixture-model")
        (folder / f"meta_{step:06d}.json").write_text(json.dumps(meta))

    def parent(self, exp, step):
        _, tag, tokens, score, fraction = ref.EXPERIMENTS[exp]
        # This fixture chooses a total that rounds to the supplied budget; it is
        # solely test data and is never written to the repository's results/.
        total = fraction / 100 * 3e18
        meta = copy.deepcopy(self.math)
        meta["compute_ledger"]["stages"].append({"uid": f"parent-{exp}", "stage": "rl",
            "step": step, "model_tag": tag, "parent": f"rl:{ref.PARENT}:772",
            "code_tokens": tokens + 100, "math_tokens": 0, "flops": total - ref.PARENT_COST,
            "data": {"rl": {"tinygsm": "tiny", "mbpp": "mbpp"}}})
        meta["compute_ledger"]["train_flops"] = total
        self.write(tag, step, meta)
        return meta, report(score / 100, total)

    def test_resolves_actual_steps_independently_and_matches_official_ledger(self):
        for exp, step in (("86", 43), ("87", 139), ("88", 217)):
            meta, official = self.parent(exp, step)
            with patch.object(ref, "stage_check"), patch.object(ref, "check_manifest_fingerprints"), \
                 patch.object(ref, "official_result", return_value=official):
                self.assertEqual(ref.parent_check(self.root, exp)[0], step)
                # A newer saved checkpoint that has not completed the target must fail.
                bad = copy.deepcopy(meta)
                bad["compute_ledger"]["stages"][-1].update(step=step + 1, code_tokens=1)
                self.write(ref.EXPERIMENTS[exp][1], step + 1, bad)
                with self.assertRaisesRegex(ValueError, "ancestry"):
                    ref.parent_check(self.root, exp)

    def test_wrong_parent_uid_ledger_or_domain_are_rejected(self):
        meta, _ = self.parent("86", 43)
        mutations = [lambda m: m["compute_ledger"]["stages"][-1].update(parent="rl:wrong:772"),
                     lambda m: m["compute_ledger"]["stages"][0].update(uid="forged"),
                     lambda m: m["compute_ledger"].update(train_flops=2e18),
                     lambda m: m["compute_ledger"]["stages"][-1].update(math_tokens=1)]
        for mutate in mutations:
            bad = copy.deepcopy(meta)
            mutate(bad)
            with self.assertRaises(ValueError):
                ref.validate_child(bad, self.math, f"rl:{ref.PARENT}:772", "code", 2_500_000)

    def test_all_existing_outputs_block_preflight(self):
        paths = tuple(self.root / str(i) for i in range(5))
        for path in paths:
            path.touch()
            with patch.object(ref, "outputs", return_value=paths):
                with self.assertRaises(FileExistsError):
                    ref.preflight(self.root, "86")
            path.unlink()

    def test_preflight_verifies_fixed_math_data_and_resolved_parent(self):
        parent, official = self.parent("87", 139)
        tokenizer = self.root / "tokenizer/tokenizer.pkl"
        tokenizer.parent.mkdir()
        tokenizer.write_bytes(b"tokenizer")
        paths = tuple(self.root / str(i) for i in range(5))
        manifest = {"spec": ref.rl.PROBLEM_SOURCES["gsm8k"], "fingerprint": "gsm",
                    "decontamination": {"exclude": ref.exclude_signature(ref.rl.excluded_problems("gsm8k"))}}
        with patch.object(ref, "outputs", return_value=paths), \
             patch.object(ref, "parent_check", return_value=(139, parent, official)), \
             patch.object(ref, "read_manifest", return_value=manifest), \
             patch.object(ref, "prepared_jsonl_hash", return_value="prepared-sha"):
            audit = ref.preflight(self.root, "87")
            self.assertEqual(audit["parent"], f"rl:{ref.EXPERIMENTS['87'][1]}:139")
            self.assertEqual(audit["parent_uid"], "parent-87")
            self.assertLess(audit["costs"]["guarded_total"], 3e18)
            self.assertEqual(audit["math_data"], {"rl": {"gsm8k": "gsm"}})
            manifest["spec"] = {}
            with self.assertRaisesRegex(ValueError, "spec/exclusions"):
                ref.preflight(self.root, "87")

    def test_start_selector_is_integer_only_even_with_nested_diagnostics(self):
        paths = tuple(self.root / str(i) for i in range(5))
        def noisy(*a):
            print("CPU budget diagnostic")
            return {"parent_step": 43}
        out, err = io.StringIO(), io.StringIO()
        with patch.object(ref, "preflight", side_effect=noisy), patch.object(ref, "outputs", return_value=paths), \
             patch("sys.argv", ["ref", "start", "--experiment", "86", "--base-dir", str(self.root)]), \
             patch.dict(os.environ), redirect_stdout(out), redirect_stderr(err):
            ref.main()
        self.assertEqual(out.getvalue(), "43\n")
        self.assertIn("CPU budget diagnostic", err.getvalue())

    def test_finish_compares_with_immediate_parent_and_records_realized_training(self):
        parent, official_parent = self.parent("86", 43)
        meta = copy.deepcopy(parent)
        last = {"uid": "new-math", "step": 12, "model_tag": ref.EXPERIMENTS["86"][0],
                "stage": "rl", "parent": f"rl:{ref.EXPERIMENTS['86'][1]}:43",
                "math_tokens": 2_510_000, "code_tokens": 0, "flops": 2.7e15,
                "data": {"rl": {"gsm8k": "gsm"}}}
        meta["compute_ledger"]["stages"].append(last)
        meta["compute_ledger"]["train_flops"] += last["flops"]
        self.write(ref.EXPERIMENTS["86"][0], 12, meta)
        paths = tuple(self.root / str(i) for i in range(5))
        audit = {"parent_step": 43, "parent": last["parent"], "parent_uid": "parent-86",
                 "parent_ledger": parent["compute_ledger"], "parent_report": official_parent,
                 "math_data": last["data"], "started_unix": 1}
        paths[3].write_text(json.dumps(audit))
        paths[2].write_text("\n".join(f"Step {i} | math | mean reward 0.250 | math 2.51e6/2.5e6 code 0/0 tokens | {i}s" for i in range(1, 13)))
        final = report(.4, meta["compute_ledger"]["train_flops"])
        with patch.object(ref, "outputs", return_value=paths), \
             patch.object(ref, "parent_check", return_value=(43, parent, official_parent)), \
             patch.object(ref, "official_result", return_value=final), patch("builtins.print"):
            ref.finish(self.root, "86")
            data = json.loads(paths[4].read_text())
            self.assertEqual(data["realized_math_tokens"], 2_510_000)
            self.assertEqual(data["optimizer_updates"], 12)
            self.assertEqual(set(data["subsets"]), set(ref.SUBSETS))
            self.assertAlmostEqual(data["score_change_points"], 40 - 38.7957)
            with self.assertRaises(FileExistsError):
                ref.finish(self.root, "86")

    def test_spooled_wrappers(self):
        for exp, label in ((86, "exp84"), (87, "exp83control"), (88, "exp85")):
            path = self.root / f"slurm-{exp}"
            shutil.copyfile(ROOT / f"runs/exp{exp}_{label}_math_rl_2p5m.sh", path)
            env = dict(os.environ, SLURM_SUBMIT_DIR=str(ROOT), EXP86_87_PATH_CHECK_ONLY="1")
            result = subprocess.run(["bash", str(path)], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), str(ROOT))

    def test_exp88_reuses_identical_final_math_target_after_completed_7p5m_code(self):
        tag, parent, code_target, score, fraction = ref.EXPERIMENTS["88"]
        self.assertEqual(ref.TOKENS, 2_500_000)
        self.assertEqual(code_target, 7_500_000)
        self.assertEqual(parent, "d12_exp85_exp83control_code_rl_7p5m")
        self.assertEqual((score, fraction), (38.8655, 70.1660))
        self.assertEqual(tag, "d12_exp88_exp85_math_rl_2p5m")

    def test_exp88_startup_records_resolved_parent_and_budget(self):
        parent, official = self.parent("88", 217)
        tokenizer = self.root / "tokenizer/tokenizer.pkl"
        tokenizer.parent.mkdir()
        tokenizer.write_bytes(b"tokenizer")
        paths = tuple(self.root / str(i) for i in range(5))
        manifest = {"spec": ref.rl.PROBLEM_SOURCES["gsm8k"], "fingerprint": "gsm",
                    "decontamination": {"exclude": ref.exclude_signature(ref.rl.excluded_problems("gsm8k"))}}
        with patch.object(ref, "outputs", return_value=paths), \
             patch.object(ref, "parent_check", return_value=(217, parent, official)), \
             patch.object(ref, "completed_math_references", return_value={"86": "verified", "87": "verified"}), \
             patch.object(ref, "read_manifest", return_value=manifest), \
             patch.object(ref, "prepared_jsonl_hash", return_value="prepared-sha"):
            audit = ref.preflight(self.root, "88")
        self.assertEqual(audit["parent"], "rl:d12_exp85_exp83control_code_rl_7p5m:217")
        self.assertEqual(audit["parent_uid"], "parent-88")
        self.assertEqual(audit["math_data"], {"rl": {"gsm8k": "gsm"}})
        self.assertLess(audit["costs"]["guarded_total"], 3e18)

    def test_completed_reference_results_require_original_reported_outcomes(self):
        reports = {ref.EXPERIMENTS[e][0]: report(s / 100, f / 100 * 3e18)
                   for e, s, f in (("86", 41.1561, 70.0768), ("87", 39.3102, 70.1661))}
        with patch.object(ref, "official_result", side_effect=lambda tag, *a: reports[tag]):
            self.assertEqual(set(ref.completed_math_references()), {"86", "87"})
            for item in reports[ref.EXPERIMENTS["87"][0]]["summary"]["subsets"].values():
                item["accuracy"] = .1
            reports[ref.EXPERIMENTS["87"][0]]["summary"]["final_score"] = .1
            with self.assertRaisesRegex(ValueError, "Exp87 official outcome"):
                ref.completed_math_references()


if __name__ == "__main__":
    unittest.main()
