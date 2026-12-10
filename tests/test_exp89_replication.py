"""CPU-only Exp89 replay and lineage guards using isolated fixture data."""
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

from nanochat.sft_prefix_audit import PrefixAudit
from nanochat.sft_token_sampler import render_plan_batch, plan_batch_examples
from scripts import exp89_replication as exp89
from tests.test_sft_token_census import FixtureTokenizer
from tests.test_exp86_87_math_refinement import report

ROOT = Path(__file__).resolve().parents[1]


class Exp89Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, cwd)
        self.tokenizer = FixtureTokenizer()
        conversation = {"messages": [{"role": "user", "content": "p"}, {"role": "assistant", "content": "a"}]}
        self.tasks = {s: [conversation] for s in ("gsm8k", "mbpp", "tinygsm", "smoltalk")}
        self.plan = {"steps": 50, "batch_size": 2, "device_batch_size": 1, "max_seq_len": 9,
                     "rows": [[(i % 4, 0)] for i in range(100)]}

    def test_passive_audit_preserves_replay_and_checks_every_update_mask(self):
        expected = exp89.replay_prefix(self.plan, self.tasks, self.tokenizer)
        audit = PrefixAudit(50, 50, 2)
        audit.initial_lrs = []
        for micro in range(100):
            x, y = render_plan_batch(self.plan, self.tasks, self.tokenizer, micro)
            before = (x.clone(), y.clone())
            audit.enqueue(plan_batch_examples(self.plan, self.tasks, self.tokenizer, micro))
            audit.consume(x, y)
            self.assertTrue(x.equal(before[0]) and y.equal(before[1]))
            if micro % 2:
                step = (micro + 1) // 2
                audit.record_applied_lr(step, 0, 0, [], 0)
                audit.finish_step(step)
        actual = audit.summary()
        exp89.compare_prefix(expected, actual)
        bad = copy.deepcopy(actual)
        bad["steps"][12]["xy_sha256"] = "different loss mask or packed tokens"
        with self.assertRaisesRegex(ValueError, "inputs/loss masks"):
            exp89.compare_prefix(expected, bad)
        bad = copy.deepcopy(actual)
        bad["optimizer_updates"] = 49
        with self.assertRaises(ValueError):
            exp89.compare_prefix(expected, bad)

    def test_reordered_inventory_changes_reconstructed_tensors(self):
        # Different source examples have different token content/length.
        other = {"messages": [{"role": "user", "content": "qq"}, {"role": "assistant", "content": "aaa"}]}
        self.tasks["gsm8k"].append(other)
        expected = exp89.replay_prefix(self.plan, self.tasks, self.tokenizer)
        altered = copy.deepcopy(self.plan)
        altered["rows"][0] = [(0, 1)]
        changed = exp89.replay_prefix(altered, self.tasks, self.tokenizer)
        self.assertNotEqual(expected["xy_prefix_sha256"], changed["xy_prefix_sha256"])

    def bases(self):
        old = {"model_config": {"depth": 12}, "mixture": {"finemath": .3, "codeparrot": .7},
               "user_config": {"num_iterations": 5040, "batch_size": 512},
               "compute_ledger": {"stages": [{"stage": "base_train", "data": {"pretrain": {"finemath": "fm", "codeparrot": "cp"}}}],
                                  "train_flops": exp89.budget()["inherited_base"]}}
        new = copy.deepcopy(old)
        new["user_config"]["init_seed"] = 123
        return old, new

    def test_base_compatibility_rejects_recipe_architecture_and_data_changes(self):
        old, new = self.bases()
        exp89.base_compatibility(old, new)
        for mutate in (lambda m: m["model_config"].update(depth=10),
                       lambda m: m["user_config"].update(batch_size=256),
                       lambda m: m["compute_ledger"]["stages"][0].update(data={})):
            bad = copy.deepcopy(new)
            mutate(bad)
            with self.assertRaises(ValueError):
                exp89.base_compatibility(old, bad)

    def test_preflight_rejects_missing_optimizer_before_replay(self):
        old, new = self.bases()
        folder = self.root / "base_checkpoints" / exp89.BASE
        folder.mkdir(parents=True)
        for name in ("model_005040.pt", "meta_005040.json"):
            (folder / name).write_text("fixture")
        tokenizer = self.root / "tokenizer/tokenizer.pkl"
        tokenizer.parent.mkdir()
        tokenizer.write_text("tokenizer")
        with patch.object(exp89, "references", return_value=({}, old, new, 99, {})):
            with self.assertRaisesRegex(ValueError, "optimizer"):
                exp89.preflight(self.root)

    def test_all_exp89_outputs_are_preserved(self):
        for path in (exp89.AUDIT, Path("results/exp89.sft_prefix.json"),
                     Path("results") / f"{exp89.TAGS[1]}.json", Path("results") / f"{exp89.TAGS[2]}.training.log",
                     self.root / "chatsft_checkpoints" / exp89.TAGS[0]):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("existing evidence")
            with self.assertRaises(FileExistsError):
                exp89.unused(self.root)
            self.assertEqual(path.read_text(), "existing evidence")
            path.unlink()

    def test_stage_stdout_is_only_resolved_integer(self):
        def noisy(*args):
            print("diagnostic")
            return 731
        out, err = io.StringIO(), io.StringIO()
        with patch.object(exp89, "verify_stage", side_effect=noisy), patch.dict(os.environ), \
             patch("sys.argv", ["exp89", "stage", "--kind", "math", "--base-dir", str(self.root)]), \
             redirect_stdout(out), redirect_stderr(err):
            exp89.main()
        self.assertEqual(out.getvalue(), "731\n")
        self.assertIn("diagnostic", err.getvalue())

    def test_valid_three_stage_flow_and_rejects_changed_inherited_uid(self):
        original, _ = self.bases()
        original["compute_ledger"]["stages"][0]["uid"] = "base-uid"
        original["compute_ledger"]["stages"][0]["flops"] = original["compute_ledger"]["train_flops"]
        expected = exp89.replay_prefix(self.plan, self.tasks, self.tokenizer)
        actual = dict(expected, steps=[{"xy_sha256": h} for h in expected["update_xy_sha256"]], last_applied_lr_multiplier=0)
        Path("results").mkdir()
        Path(exp89.PLAN).write_text("fixture-plan")
        exp89.AUDIT.write_text(json.dumps({"plan_sha256": exp89.sha256_file(exp89.PLAN),
            "parent": f"base:{exp89.BASE}:5040", "parent_ledger": original["compute_ledger"], "expected_prefix": expected}))
        Path("results/exp89.sft_prefix.json").write_text(json.dumps(actual))
        user = {"num_iterations": 50, "batch_size": 512, "device_batch_size": 32,
                "init_lr_frac": .8, "warmup_ratio": 0., "warmdown_ratio": .5, "final_lr_frac": 0.,
                "mixture": "original", "token_balanced_candidate": "Exp83Control",
                "load_optimizer": 1, "require_optimizer_state": 1, "replicate_exp83_control": True}
        sft = copy.deepcopy(original)
        stage = {"stage": "sft", "uid": "sft-uid", "parent": f"base:{exp89.BASE}:5040", "flops": exp89.budget()["new_sft"]}
        sft["compute_ledger"]["stages"].append(stage)
        sft["compute_ledger"]["train_flops"] += stage["flops"]
        sft.update(user_config=user, token_balanced={"rows_sha256": "same"}, sft_prefix_audit=actual)
        metas = {exp89.BASE: (5040, original), exp89.TAGS[0]: (50, sft),
                 exp89.REFERENCE_TAGS["Exp83Control"][0]: (50, sft)}
        parent = sft
        for i, step in ((1, 755), (2, 151)):
            meta = copy.deepcopy(parent)
            domain = "math" if i == 1 else "code"
            stage = {"stage": "rl", "uid": f"{domain}-uid", "parent": f"{'sft' if i == 1 else 'rl'}:{exp89.TAGS[i-1]}:{metas[exp89.TAGS[i-1]][0]}",
                     "flops": 3e16 if i == 1 else 8e15, "math_tokens": 30_000_001 if i == 1 else 0,
                     "code_tokens": 7_500_001 if i == 2 else 0,
                     "data": {"rl": {"gsm8k": "gsm"} if i == 1 else {"tinygsm": "tiny", "mbpp": "mbpp"}}}
            meta["compute_ledger"]["stages"].append(stage)
            meta["compute_ledger"]["train_flops"] += stage["flops"]
            metas[exp89.TAGS[i]] = (step, meta)
            parent = meta
        with patch.object(exp89, "checkpoint", side_effect=lambda root, source, tag, step=None: metas[tag]), \
             patch.object(exp89, "check_manifest_fingerprints"), \
             patch.object(exp89, "official_result", side_effect=lambda tag, *a: report(.4, metas[tag][1]["compute_ledger"]["train_flops"])), \
             redirect_stderr(io.StringIO()):
            self.assertEqual(exp89.verify_stage(self.root, "code"), 151)
            metas[exp89.TAGS[2]][1]["compute_ledger"]["stages"][0]["uid"] = "forged"
            with self.assertRaisesRegex(ValueError, "ancestry"):
                exp89.verify_stage(self.root, "code")

    def test_spooled_wrapper_and_cpu_budget(self):
        spool = self.root / "slurm_script"
        shutil.copyfile(ROOT / "runs/exp89_exp48_recipe_replication.sh", spool)
        env = dict(os.environ, SLURM_SUBMIT_DIR=str(ROOT), EXP89_PATH_CHECK_ONLY="1")
        run = subprocess.run(["bash", str(spool)], env=env, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.strip(), str(ROOT))
        cost = exp89.budget()
        self.assertLess(cost["guarded_total"], 3e18)
        self.assertAlmostEqual(cost["projected_total"] - cost["inherited_base"], cost["incremental_exploration"], delta=512)


if __name__ == "__main__":
    unittest.main()
