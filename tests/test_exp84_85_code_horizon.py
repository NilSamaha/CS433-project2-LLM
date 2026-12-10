"""Isolated CPU checks; no real training/evaluation or result fixtures in the repo."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import exp84_85_code_horizon as horizon

ROOT = Path(__file__).resolve().parents[1]


class HorizonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_budget_and_two_independent_horizons(self):
        a, b = horizon.costs("84"), horizon.costs("85")
        self.assertEqual(b["code_target"], 3 * a["code_target"])
        self.assertAlmostEqual(b["planned_increment"], 3 * a["planned_increment"], delta=2)
        self.assertLess(b["guarded_total"], 3e18)
        self.assertNotEqual(horizon.EXPERIMENTS["84"][0], horizon.EXPERIMENTS["85"][0])

    def test_every_existing_output_blocks_preflight(self):
        # Patch cwd-dependent output paths into an isolated fixture.
        for position in range(5):
            paths = tuple(self.root / str(i) for i in range(5))
            paths[position].touch()
            with patch.object(horizon, "output_paths", return_value=paths):
                with self.assertRaises(FileExistsError):
                    horizon.preflight(self.root, "84")
            paths[position].unlink()

    def test_parent_uid_and_compute_are_mandatory(self):
        base = {"stages": [{"uid": "base"}, {"uid": "sft"}, {"uid": horizon.PARENT_UID}],
                "train_flops": horizon.PARENT_COST}
        for mutation in (lambda l: l["stages"][-1].update(uid="wrong"),
                         lambda l: l.update(train_flops=horizon.PARENT_COST + 1e15)):
            ledger = copy.deepcopy(base)
            mutation(ledger)
            with patch.object(horizon, "verify_results"), patch.object(horizon, "stage_check"), \
                 patch.object(horizon, "checkpoint", return_value=(772, {"compute_ledger": ledger})):
                with self.assertRaisesRegex(ValueError, "parent compute or ancestry"):
                    horizon.preflight(self.root, "84")

    def test_result_verification_rejects_bad_score_and_budget(self):
        reports = {}
        for arm, tags in horizon.TAGS.items():
            for i, tag in enumerate(tags):
                score = horizon.EXPECTED[arm][i] / 100
                total = horizon.EXPECTED_BUDGETS[arm][i] / 100 * 3e18
                reports[tag] = {"summary": {"final_score": score, "subsets": {
                    k: {"n": n, "accuracy": score} for k, n in horizon.SUBSETS.items()}},
                    "budget": {"pretrain_flops": 2e18, "sft_flops": 1e16,
                               "rl_flops": total - 2e18 - 1e16, "total_flops": total,
                               "fraction_of_budget": total / 3e18}}
        with patch.object(horizon, "official_result", side_effect=lambda tag, *a: reports[tag]):
            self.assertEqual(len(horizon.verify_results()), 6)
            target = reports[horizon.TAGS["Exp83Control"][2]]
            target["summary"]["final_score"] += .01
            with self.assertRaisesRegex(ValueError, "Score arithmetic"):
                horizon.verify_results()
            target["summary"]["final_score"] -= .01
            target["budget"]["total_flops"] += 1e15
            with self.assertRaisesRegex(ValueError, "Budget arithmetic"):
                horizon.verify_results()

    def test_spooled_wrappers_resolve_repository(self):
        for exp, suffix in ((84, "2p5m"), (85, "7p5m")):
            path = self.root / f"slurm-{exp}"
            shutil.copyfile(ROOT / f"runs/exp{exp}_exp83control_code_rl_{suffix}.sh", path)
            env = dict(os.environ, SLURM_SUBMIT_DIR=str(ROOT), EXP84_85_PATH_CHECK_ONLY="1")
            run = subprocess.run(["bash", str(path)], env=env, text=True, capture_output=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(run.stdout.strip(), str(ROOT))

    def test_finished_run_records_realized_tokens_rewards_and_rejects_wrong_parent(self):
        paths = tuple(self.root / str(i) for i in range(5))
        parent = {"model_config": {}, "compute_ledger": {"stages": [{"uid": "inherited"}],
                                                          "train_flops": horizon.PARENT_COST}}
        data = {"rl": {"tinygsm": "tiny", "mbpp": "mbpp"}}
        startup = {"parent_ledger": parent["compute_ledger"], "code_reference_data": data,
                   "started_unix": 1}
        paths[3].write_text(json.dumps(startup))
        paths[2].write_text("Step 1 | code | mean reward 0.125 | math 0/0 code 2.51e6/2.5e6 tokens | 60s\n")
        last = {"uid": "new", "parent": f"rl:{horizon.PARENT}:772", "stage": "rl", "data": data,
                "math_tokens": 0, "code_tokens": 2_510_000, "flops": 2.7e15}
        meta = {"model_config": {}, "compute_ledger": {
            "stages": parent["compute_ledger"]["stages"] + [last],
            "train_flops": horizon.PARENT_COST + last["flops"]}}
        report = {"budget": {"total_flops": meta["compute_ledger"]["train_flops"]},
                  "summary": {"final_score": .4, "subsets": {k: {"accuracy": .4} for k in horizon.SUBSETS}}}
        refs = {horizon.PARENT: report, horizon.TAGS["Exp83Control"][2]: report}
        with patch.object(horizon, "output_paths", return_value=paths), \
             patch.object(horizon, "checkpoint", side_effect=lambda root, source, tag, *a: (772, parent) if tag == horizon.PARENT else (1, meta)), \
             patch.object(horizon, "official_result", return_value=report), \
             patch.object(horizon, "verify_results", return_value=refs), patch("builtins.print"):
            horizon.summarize(self.root, "84")
            metrics = json.loads(paths[4].read_text())
            self.assertEqual(metrics["realized_code_tokens"], 2_510_000)
            self.assertEqual(metrics["training_reward_updates"][0]["reward_rounded"], .125)
            self.assertEqual(metrics["optimizer_updates"], 1)
            paths[4].unlink()
            last["parent"] = "rl:wrong:772"
            with self.assertRaisesRegex(ValueError, "Incorrect final ancestry"):
                horizon.summarize(self.root, "84")


if __name__ == "__main__":
    unittest.main()
