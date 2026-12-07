"""Isolated Slurm-spool startup and size-specific budget guards for Exp65/66."""

import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

from scripts.exp65_66_budget import costs, preflight
from tests.test_exp34_49_53_runners import ROOT, run, setup_shell, write

RUNNERS = {
    65: ("exp65_compute_optimal_d8.sh", 8, 512, 13195),
    66: ("exp66_compute_optimal_d10.sh", 10, 640, 7894),
}
REFERENCE_TAGS = (
    "d12_exp48_code_heavy_long_rl",
    "d12_exp58_exp48_code_rl_5m",
    "d12_exp59_exp58_math_rl_5m",
)


def setup_pipeline(root, exp):
    name, depth, width, steps = RUNNERS[exp]
    runner, work, env = setup_shell(root, name, "exp65_66_pipeline_common.sh", spool=True)
    write(work / "scripts" / "exp65_66_budget.py",
          (ROOT / "scripts" / "exp65_66_budget.py").read_text())
    write(work / "configs" / "mixtures" / "exp20_code_heavy.json",
          (ROOT / "configs" / "mixtures" / "exp20_code_heavy.json").read_text())
    for tag in REFERENCE_TAGS:
        write(work / "results" / f"{tag}.json",
              (ROOT / "results" / f"{tag}.json").read_text())
    base = Path(env["FIXTURE_BASE"])
    for path in ("tokenizer/tokenizer.pkl", "tokenizer/token_bytes.pt",
                 "data/finemath/manifest.json", "data/codeparrot/manifest.json"):
        write(base / path, "fixture")
    for source in ("gsm8k", "mbpp", "tinygsm", "smoltalk"):
        write(base / "data" / "sft" / source / "manifest.json", "{}")
        write(base / "data" / "sft" / source / "train.jsonl", "{}\n")
    for source in ("gsm8k", "tinygsm", "mbpp"):
        write(base / "data" / "rl" / source / "manifest.json", "{}")
        write(base / "data" / "rl" / source / "train.jsonl", "{}\n")
    return runner, work, env, depth, width, steps


class Exp65_66RunnerTests(unittest.TestCase):
    def test_spooled_wrappers_reach_pretraining_with_explicit_global_batch(self):
        for exp in RUNNERS:
            with self.subTest(exp=exp), tempfile.TemporaryDirectory() as temp:
                runner, work, env, depth, width, steps = setup_pipeline(Path(temp), exp)
                self.assertEqual(runner.name, "slurm_script")
                result = run(runner, work, env)
                self.assertEqual(result.returncode, 89, result.stdout + result.stderr)
                self.assertIn(f"Preflight: d{depth}/{width}; batch 512; device batch 32; gradient accumulation 16", result.stdout)
                call = shlex.split(Path(env["CALL_LOG"]).read_text().strip())
                self.assertEqual(call[:3], ["-u", "-m", "scripts.base_train"])
                for argument in (f"--depth={depth}", "--aspect-ratio=64", "--head-dim=128",
                                 "--max-seq-len=1024", "--window-pattern=L",
                                 f"--num-iterations={steps}", "--batch-size=512",
                                 "--device-batch-size=32", "--log-packed-source-tokens",
                                 f"--model-tag=d{depth}_exp{exp}_code_heavy_compute_matched_base"):
                    self.assertIn(argument, call)
                self.assertIn("--mixture=configs/mixtures/exp20_code_heavy.json", call)

    def test_missing_inputs_and_existing_outputs_stop_before_training(self):
        with tempfile.TemporaryDirectory() as temp:
            runner, work, env, *_ = setup_pipeline(Path(temp), 65)
            (Path(env["FIXTURE_BASE"]) / "data" / "finemath" / "manifest.json").unlink()
            result = run(runner, work, env)
            self.assertIn("Missing required file", result.stderr)
            self.assertFalse(Path(env["CALL_LOG"]).exists())
        with tempfile.TemporaryDirectory() as temp:
            runner, work, env, *_ = setup_pipeline(Path(temp), 66)
            (Path(env["FIXTURE_BASE"]) / "base_checkpoints" /
             "d10_exp66_code_heavy_compute_matched_base").mkdir(parents=True)
            result = run(runner, work, env)
            self.assertIn("Checkpoint target already exists", result.stderr)
            self.assertFalse(Path(env["CALL_LOG"]).exists())

    def test_preflight_costs_match_reference_with_margin(self):
        for exp, (_, depth, width, steps) in RUNNERS.items():
            with self.subTest(exp=exp):
                _model, pre, sft, planned, conservative, target = costs(depth, width, steps)
                self.assertLess(pre + sft + 1.2 * sum(conservative), 3e18)
                self.assertLess(abs((pre + sft + 1.2 * sum(conservative)) / target - 1), 0.001)
                self.assertLess(pre + sft + sum(planned), 3e18)
        with self.assertRaises(AssertionError):
            preflight(str(ROOT / "configs" / "mixtures" / "exp20_code_heavy.json"),
                      8, 512, 13195, 256, 32)

    def test_checkpoint_guard_checks_actual_batch_packed_tokens_and_ledger(self):
        with tempfile.TemporaryDirectory() as temp:
            _runner, work, env, depth, width, steps = setup_pipeline(Path(temp), 65)
            tag = "d8_exp65_code_heavy_compute_matched_base"
            pre = costs(depth, width, steps)[1]
            checkpoint = Path(env["FIXTURE_BASE"]) / "base_checkpoints" / tag
            write(checkpoint / f"model_{steps:06d}.pt", "fixture")
            packed = {"finemath": 2_075_394_048,
                      "codeparrot": steps * 512 * 1024 - 2_075_394_048}
            meta = {
                "step": steps,
                "model_config": {"n_layer": depth, "n_embd": width,
                                 "sequence_len": 1024, "n_head": 4, "window_pattern": "L"},
                "batch_size": 512, "device_batch_size": 32,
                "user_config": {"num_iterations": steps, "log_packed_source_tokens": True},
                "mixture": {"finemath": .3, "codeparrot": .7},
                "dataloader_state_dict": {"packed_tokens": packed,
                                          "sources": {"finemath": {"epoch": 3},
                                                      "codeparrot": {"epoch": 8}}},
                "compute_ledger": {"train_flops": pre, "stages": [
                    {"stage": "base_train", "model_tag": tag, "step": steps,
                     "flops": pre}]},
            }
            write(checkpoint / f"meta_{steps:06d}.json", meta)
            report = json.loads((ROOT / "results" / "d12_exp48_code_heavy_long_sft.json").read_text())
            report["model"] = f"base:{tag}:{steps}"
            report["budget"]["pretrain_flops"] = pre
            report["budget"]["sft_flops"] = 0.0
            report["budget"]["total_flops"] = pre
            write(work / "results" / f"{tag}.json", report)
            cmd = [sys.executable, "-m", "scripts.exp65_66_budget", "verify", "base", tag,
                   "none", str(steps), "1", "1", "1", "1", env["FIXTURE_BASE"],
                   str(depth), str(width), str(steps)]
            passed = subprocess.run(cmd, cwd=work, env=env, text=True, capture_output=True)
            self.assertEqual(passed.returncode, 0, passed.stderr)
            self.assertEqual(passed.stdout.strip(), str(steps))
            meta["batch_size"] = 256
            write(checkpoint / f"meta_{steps:06d}.json", meta)
            rejected = subprocess.run(cmd, cwd=work, env=env, text=True, capture_output=True)
            self.assertNotEqual(rejected.returncode, 0)
            meta["batch_size"] = 512
            meta["dataloader_state_dict"]["packed_tokens"]["codeparrot"] -= 1
            write(checkpoint / f"meta_{steps:06d}.json", meta)
            rejected = subprocess.run(cmd, cwd=work, env=env, text=True, capture_output=True)
            self.assertNotEqual(rejected.returncode, 0)
            meta["dataloader_state_dict"]["packed_tokens"]["codeparrot"] += 1
            meta["compute_ledger"]["train_flops"] = 2.99e18
            meta["compute_ledger"]["stages"][0]["flops"] = 2.99e18
            report["budget"]["pretrain_flops"] = 2.99e18
            report["budget"]["total_flops"] = 2.99e18
            write(checkpoint / f"meta_{steps:06d}.json", meta)
            write(work / "results" / f"{tag}.json", report)
            blocked = subprocess.run(cmd, cwd=work, env=env, text=True, capture_output=True)
            self.assertNotEqual(blocked.returncode, 0)
            self.assertIn("Insufficient remaining training budget", blocked.stderr)

    def test_sft_guard_rejects_wrong_parent_lineage(self):
        with tempfile.TemporaryDirectory() as temp:
            _runner, work, env, depth, width, steps = setup_pipeline(Path(temp), 66)
            base_tag = "d10_exp66_code_heavy_compute_matched_base"
            tag = "d10_exp66_code_heavy_compute_matched_sft"
            _model, pre, sft, *_ = costs(depth, width, steps)
            checkpoint = Path(env["FIXTURE_BASE"]) / "chatsft_checkpoints" / tag
            write(checkpoint / "model_000085.pt", "fixture")
            meta = {
                "step": 85,
                "model_config": {"n_layer": depth, "n_embd": width,
                                 "sequence_len": 1024, "n_head": 5, "window_pattern": "L"},
                "compute_ledger": {"train_flops": pre + sft, "stages": [
                    {"stage": "base_train", "model_tag": base_tag, "step": steps,
                     "flops": pre},
                    {"stage": "sft", "model_tag": tag, "step": 85, "flops": sft,
                     "parent": f"base:{base_tag}:{steps}"}]},
            }
            write(checkpoint / "meta_000085.json", meta)
            report = json.loads((ROOT / "results" / "d12_exp48_code_heavy_long_sft.json").read_text())
            report["model"] = f"sft:{tag}:85"
            report["budget"]["pretrain_flops"] = pre
            report["budget"]["sft_flops"] = sft
            report["budget"]["total_flops"] = pre + sft
            write(work / "results" / f"{tag}.json", report)
            cmd = [sys.executable, "-m", "scripts.exp65_66_budget", "verify", "sft", tag,
                   f"base:{base_tag}:{steps}", "85", "0", "1", "1", "1",
                   env["FIXTURE_BASE"], str(depth), str(width), str(steps)]
            passed = subprocess.run(cmd, cwd=work, env=env, text=True, capture_output=True)
            self.assertEqual(passed.returncode, 0, passed.stderr)
            meta["compute_ledger"]["stages"][-1]["parent"] = "base:wrong:7894"
            write(checkpoint / "meta_000085.json", meta)
            rejected = subprocess.run(cmd, cwd=work, env=env, text=True, capture_output=True)
            self.assertNotEqual(rejected.returncode, 0)


if __name__ == "__main__":
    unittest.main()
