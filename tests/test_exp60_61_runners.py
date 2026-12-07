"""Isolated Slurm-spool startup and ledger guards for the long pipelines."""

import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

from scripts.plan_budget import build_model, stage_cost
from tests.test_exp34_49_53_runners import ROOT, run, setup_shell, write


RUNNERS = {60: ("exp60_code_heavy_6300.sh", 6300),
           61: ("exp61_code_heavy_7000.sh", 7000)}
REFERENCE_TAGS = (
    "d12_exp48_code_heavy_long_rl",
    "d12_exp40_exp20_math_rl_30m",
    "d12_exp46_exp40_code_rl_5m",
    "d12_exp52_exp46_math_rl_5m",
)


def setup_long(root, exp):
    name, steps = RUNNERS[exp]
    runner, work, env = setup_shell(root, name, "exp60_61_long_pipeline_common.sh",
                                    spool=True)
    write(work / "scripts" / "exp60_61_budget.py",
          (ROOT / "scripts" / "exp60_61_budget.py").read_text())
    write(work / "configs" / "mixtures" / "exp20_code_heavy.json",
          (ROOT / "configs" / "mixtures" / "exp20_code_heavy.json").read_text())
    for tag in REFERENCE_TAGS:
        write(work / "results" / f"{tag}.json",
              (ROOT / "results" / f"{tag}.json").read_text())
    base = Path(env["FIXTURE_BASE"])
    for name in ("tokenizer/tokenizer.pkl", "tokenizer/token_bytes.pt",
                 "data/finemath/manifest.json", "data/codeparrot/manifest.json"):
        write(base / name, "fixture")
    for name in ("gsm8k", "mbpp", "tinygsm", "smoltalk"):
        write(base / "data" / "sft" / name / "manifest.json", "{}")
        write(base / "data" / "sft" / name / "train.jsonl", "{}\n")
    for name in ("gsm8k", "tinygsm", "mbpp"):
        write(base / "data" / "rl" / name / "manifest.json", "{}")
        write(base / "data" / "rl" / name / "train.jsonl", "{}\n")
    return runner, work, env, steps


class LongPipelineStartupTests(unittest.TestCase):
    def test_both_spooled_runners_reach_pretraining_with_distinct_tags(self):
        for exp in RUNNERS:
            with self.subTest(exp=exp), tempfile.TemporaryDirectory() as temp:
                runner, work, env, steps = setup_long(Path(temp), exp)
                self.assertEqual(runner.name, "slurm_script")
                result = run(runner, work, env)
                self.assertEqual(result.returncode, 89, result.stdout + result.stderr)
                self.assertIn("Preflight: official", result.stdout)
                call = shlex.split(Path(env["CALL_LOG"]).read_text().strip())
                self.assertEqual(call[:3], ["-u", "-m", "scripts.base_train"])
                self.assertIn(f"--num-iterations={steps}", call)
                self.assertIn(f"--model-tag=d12_exp{exp}_code_heavy_{steps}_base", call)
                self.assertIn("--device-batch-size=32", call)
                self.assertIn("--mixture=configs/mixtures/exp20_code_heavy.json", call)

    def test_missing_input_or_existing_output_stops_before_training(self):
        with tempfile.TemporaryDirectory() as temp:
            runner, work, env, _ = setup_long(Path(temp), 60)
            (Path(env["FIXTURE_BASE"]) / "data" / "finemath" / "manifest.json").unlink()
            result = run(runner, work, env)
            self.assertIn("Missing required file", result.stderr)
            self.assertFalse(Path(env["CALL_LOG"]).exists())
        with tempfile.TemporaryDirectory() as temp:
            runner, work, env, _ = setup_long(Path(temp), 61)
            (Path(env["FIXTURE_BASE"]) / "base_checkpoints" /
             "d12_exp61_code_heavy_7000_base").mkdir(parents=True)
            result = run(runner, work, env)
            self.assertIn("Checkpoint target already exists", result.stderr)
            self.assertFalse(Path(env["CALL_LOG"]).exists())

    def test_selected_base_step_and_ledger_must_match_official_result(self):
        with tempfile.TemporaryDirectory() as temp:
            _runner, work, env, steps = setup_long(Path(temp), 60)
            tag = "d12_exp60_code_heavy_6300_base"
            cost = stage_cost({"stage": "pretraining", "steps": steps, "batch_size": 512},
                              build_model({}))[1]
            checkpoint = Path(env["FIXTURE_BASE"]) / "base_checkpoints" / tag
            write(checkpoint / "model_006300.pt", "fixture")
            meta = {"step": 6300,
                    "model_config": {"n_layer": 12, "n_embd": 768, "sequence_len": 1024,
                                     "n_head": 6, "window_pattern": "L"},
                    "compute_ledger": {"train_flops": cost, "stages": [
                        {"stage": "base_train", "model_tag": tag, "step": 6300, "flops": cost}]}}
            write(checkpoint / "meta_006300.json", meta)
            report = json.loads((ROOT / "results" / "d12_exp48_code_heavy_long_sft.json").read_text())
            report["model"] = f"base:{tag}:6300"
            report["budget"]["total_flops"] = cost
            write(work / "results" / f"{tag}.json", report)
            cmd = [sys.executable, "-m", "scripts.exp60_61_budget", "verify",
                   "base", tag, "none", "6300", "1", "1", "1", "1", env["FIXTURE_BASE"]]
            verified = subprocess.run(cmd, cwd=work, env=env, text=True, capture_output=True)
            self.assertEqual(verified.returncode, 0, verified.stderr)
            self.assertEqual(verified.stdout.strip(), "6300")
            meta["compute_ledger"]["train_flops"] = 0
            write(checkpoint / "meta_006300.json", meta)
            rejected = subprocess.run(cmd, cwd=work, env=env, text=True, capture_output=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("AssertionError", rejected.stderr)
            near_limit = 2.99e18
            meta["compute_ledger"]["train_flops"] = near_limit
            meta["compute_ledger"]["stages"][0]["flops"] = near_limit
            write(checkpoint / "meta_006300.json", meta)
            report["budget"]["total_flops"] = near_limit
            write(work / "results" / f"{tag}.json", report)
            blocked = subprocess.run(cmd, cwd=work, env=env, text=True, capture_output=True)
            self.assertNotEqual(blocked.returncode, 0)
            self.assertIn("Insufficient remaining training budget", blocked.stderr)


if __name__ == "__main__":
    unittest.main()
