import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.exp83_feasibility import SLOTS, make_targets
from scripts import exp83_refinement as exp83


class Exp83TargetTests(unittest.TestCase):
    def setUp(self):
        self.audit = {"optimizer_updates": 50, "consumed_microbatches": 800,
                      "target_slots": SLOTS, "supervised_targets": 19_472_221,
                      "source_supervised_tokens": {"gsm8k": 1_758_626, "mbpp": 211_050,
                                                   "tinygsm": 2_154_042, "smoltalk": 15_348_503}}

    def test_prespecified_reallocation_preserves_gsm_share(self):
        plans = make_targets(self.audit)
        control, treatment = plans["Exp83Control"], plans["Exp83Treatment"]
        self.assertEqual(treatment["gsm8k"], control["gsm8k"])
        self.assertAlmostEqual(treatment["mbpp"], 2 * control["mbpp"])
        self.assertAlmostEqual(treatment["tinygsm"], 1.25 * control["tinygsm"])
        self.assertAlmostEqual(sum(treatment.values()), 1)
        self.assertLess(treatment["smoltalk"], control["smoltalk"])

    def test_rejects_unmatched_consumption(self):
        bad = copy.deepcopy(self.audit)
        bad["consumed_microbatches"] = 799
        with self.assertRaises(ValueError):
            make_targets(bad)
        bad = copy.deepcopy(self.audit)
        bad["source_supervised_tokens"]["mbpp"] -= 1
        with self.assertRaises(ValueError):
            make_targets(bad)


class Exp83AncestryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        previous_cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, previous_cwd)
        self.config = {"n_layer": 12, "n_embd": 768, "sequence_len": 1024,
                       "n_head": 6, "window_pattern": "L"}
        self.base = {"uid": "base-uid", "stage": "base_train", "model_tag": exp83.BASE,
                     "step": 5040, "flops": exp83.BASE_COST}
        self.scores = {}
        self._write_checkpoint("base_checkpoints", exp83.BASE, 5040, [self.base])
        self.plan = {"candidates": {arm: {"rows_sha256": "planned-rows"} for arm in exp83.TAGS}}
        self.mock_plan = patch.object(exp83, "plan_check", return_value=self.plan)
        self.mock_plan.start()
        self.addCleanup(self.mock_plan.stop)
        self.mock_result = patch.object(exp83, "official_result", side_effect=self._result)
        self.mock_result.start()
        self.addCleanup(self.mock_result.stop)

    def _write_checkpoint(self, folder, tag, step, stages, **extra):
        path = self.root / folder / tag
        path.mkdir(parents=True, exist_ok=True)
        (path / f"model_{step:06d}.pt").write_bytes(b"model")
        ledger = {"stages": copy.deepcopy(stages), "train_flops": sum(s["flops"] for s in stages)}
        meta = {"step": step, "model_config": self.config, "compute_ledger": ledger, **extra}
        (path / f"meta_{step:06d}.json").write_text(json.dumps(meta))
        self.scores[tag] = ledger["train_flops"]
        return path

    def _result(self, tag, source, step=None):
        total = self.scores.get(tag, 2.1e18)
        return {"summary": {"final_score": 0.375268 if "control_math" in tag else 0.363726},
                "budget": {"total_flops": total, "fraction_of_budget": total / 3e18}}

    def _arm(self, candidate, with_code=False):
        sft_tag, math_tag, code_tag = exp83.TAGS[candidate]
        math_step = exp83.MATH_STEPS[candidate]
        sft = {"uid": f"{candidate}-sft-uid", "stage": "sft", "model_tag": sft_tag,
               "step": 50, "flops": exp83.SFT_COST, "parent": f"base:{exp83.BASE}:5040",
               "token_balanced": {"rows_sha256": "planned-rows"}}
        user = {"require_optimizer_state": 1, "load_optimizer": 1, "source": "base",
                "model_tag": exp83.BASE, "model_step": 5040, "num_iterations": 50,
                "batch_size": 512, "device_batch_size": 32, "init_lr_frac": .8,
                "warmup_ratio": 0.0, "warmdown_ratio": .5, "final_lr_frac": 0.0}
        sft_path = self._write_checkpoint("chatsft_checkpoints", sft_tag, 50,
                                          [self.base, sft], user_config=user, max_seq_len=1024)
        (sft_path / "optim_000050_rank0.pt").write_bytes(b"optimizer")
        math_stage = {"uid": f"{candidate}-math-uid", "stage": "rl", "model_tag": math_tag,
                      "step": math_step, "flops": 3.3e16,
                      "parent": f"sft:{sft_tag}:50", "data": {"rl": {"gsm8k": "fp"}}}
        self._write_checkpoint("chatrl_checkpoints", math_tag, math_step,
                               [self.base, sft, math_stage])
        if with_code:
            code = {"uid": f"{candidate}-code-uid", "stage": "rl", "model_tag": code_tag,
                    "step": 101, "flops": 5e15,
                    "parent": f"rl:{math_tag}:{math_step}",
                    "data": {"rl": {"tinygsm": "fp", "mbpp": "fp"}}}
            self._write_checkpoint("chatrl_checkpoints", code_tag, 101,
                                   [self.base, sft, math_stage, code])
        return sft_tag, math_tag, code_tag

    def _change_meta(self, folder, tag, step, change):
        path = self.root / folder / tag / f"meta_{step:06d}.json"
        meta = json.loads(path.read_text())
        change(meta)
        path.write_text(json.dumps(meta))

    def test_observed_math_parent_was_off_by_one_but_full_lineage_passes(self):
        for arm in exp83.TAGS:
            sft_tag, _, _ = self._arm(arm)
            self.assertNotEqual(f"sft:{sft_tag}:5040", f"sft:{sft_tag}:50")
            self.assertEqual(exp83.stage_check(self.root, "unused", arm, "sft")[0], 50)
            self.assertEqual(exp83.stage_check(self.root, "unused", arm, "math")[0],
                             exp83.MATH_STEPS[arm])

    def test_valid_code_continuation_lineage(self):
        self._arm("Exp83Control", with_code=True)
        self.assertEqual(exp83.stage_check(self.root, "unused", "Exp83Control", "code")[0], 101)

    def test_valid_continuation_preflight_uses_completed_math_step(self):
        self._arm("Exp83Treatment")
        with patch.object(exp83, "verify_stage", return_value=None), \
             patch.object(exp83, "build_model", return_value=object()), \
             patch.object(exp83, "stage_cost", return_value=("code", 5e15)):
            step, score, _, _ = exp83.continuation_preflight(self.root, "unused", "Exp83Treatment")
        self.assertEqual(step, 764)
        self.assertAlmostEqual(score, 0.363726)

    def test_wrong_parent_or_inherited_uid_is_rejected(self):
        _, tag, _ = self._arm("Exp83Treatment")
        step = exp83.MATH_STEPS["Exp83Treatment"]
        self._change_meta("chatrl_checkpoints", tag, step,
                          lambda m: m["compute_ledger"]["stages"][-1].update(parent="sft:wrong:50"))
        with self.assertRaisesRegex(ValueError, "ancestry changed"):
            exp83.stage_check(self.root, "unused", "Exp83Treatment", "math")
        self._change_meta("chatrl_checkpoints", tag, step,
                          lambda m: (m["compute_ledger"]["stages"][-1].update(parent=f"sft:{exp83.TAGS['Exp83Treatment'][0]}:50"),
                                     m["compute_ledger"]["stages"][1].update(uid="forged-uid")))
        with self.assertRaisesRegex(ValueError, "ancestry changed"):
            exp83.stage_check(self.root, "unused", "Exp83Treatment", "math")

    def test_reused_new_stage_uid_is_rejected(self):
        _, tag, _ = self._arm("Exp83Control")
        step = exp83.MATH_STEPS["Exp83Control"]
        self._change_meta("chatrl_checkpoints", tag, step,
                          lambda m: m["compute_ledger"]["stages"][-1].update(uid="base-uid"))
        with self.assertRaisesRegex(ValueError, "ancestry changed"):
            exp83.stage_check(self.root, "unused", "Exp83Control", "math")

    def test_existing_code_output_is_rejected(self):
        _, _, tag = self._arm("Exp83Control")
        with patch.object(exp83, "verify_stage", return_value=None):
            # The preflight reaches the output guard after valid SFT/math lineage.
            with patch.object(exp83, "build_model", return_value=object()), \
                 patch.object(exp83, "stage_cost", return_value=("code", 5e15)):
                (self.root / "chatrl_checkpoints" / tag).mkdir(parents=True)
                with self.assertRaises(FileExistsError):
                    exp83.continuation_preflight(self.root, "unused", "Exp83Control")


if __name__ == "__main__":
    unittest.main()
