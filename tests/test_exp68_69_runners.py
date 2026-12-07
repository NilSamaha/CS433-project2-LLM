"""CPU-only startup, Slurm spool and ledger tests for short SFT schedules."""

import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

from scripts.exp68_69_budget import costs
from tests.test_exp34_49_53_runners import ROOT, run, setup_shell, write


BASE_TAG = "d12_exp48_code_heavy_long_base"
REFERENCES = (
    "d12_exp48_code_heavy_long_sft",
    "d12_exp48_code_heavy_long_rl",
    "d12_exp58_exp48_code_rl_5m",
    "d12_exp59_exp58_math_rl_5m",
)
RUNNERS = {68: ("exp68_sft25.sh", 25), 69: ("exp69_sft50.sh", 50)}
CONFIG = {"n_layer": 12, "n_embd": 768, "sequence_len": 1024,
          "n_head": 6, "window_pattern": "L"}


def fixture(root, exp):
    name, steps = RUNNERS[exp]
    runner, work, env = setup_shell(root, name, "exp68_69_sft_duration_common.sh",
                                    spool=True)
    write(work / "scripts" / "exp68_69_budget.py",
          (ROOT / "scripts" / "exp68_69_budget.py").read_text())
    for tag in REFERENCES:
        write(work / "results" / f"{tag}.json",
              (ROOT / "results" / f"{tag}.json").read_text())
    base = Path(env["FIXTURE_BASE"])
    for source in ("finemath", "codeparrot"):
        write(base / "data" / source / "manifest.json", {"fingerprint": f"{source}-fixture"})
    for source in ("gsm8k", "mbpp", "tinygsm", "smoltalk"):
        write(base / "data" / "sft" / source / "manifest.json",
              {"fingerprint": f"{source}-fixture"})
        write(base / "data" / "sft" / source / "train.jsonl", "{}\n")
    for source in ("gsm8k", "mbpp", "tinygsm"):
        write(base / "data" / "rl" / source / "manifest.json", "{}")
        write(base / "data" / "rl" / source / "train.jsonl", "{}\n")
    for path in ("tokenizer/tokenizer.pkl", "tokenizer/token_bytes.pt"):
        write(base / path, "fixture")
    checkpoint = base / "base_checkpoints" / BASE_TAG
    base_flops = costs(steps)[0]
    stage = {"stage": "base_train", "model_tag": BASE_TAG, "step": 5040,
             "flops": base_flops,
             "data": {"pretrain": {"finemath": "finemath-fixture",
                                   "codeparrot": "codeparrot-fixture"}}}
    meta = {"step": 5040, "model_config": CONFIG,
            "compute_ledger": {"train_flops": base_flops, "stages": [stage]}}
    write(checkpoint / "model_005040.pt", "fixture")
    write(checkpoint / "meta_005040.json", meta)
    write(checkpoint / "optim_005040_rank0.pt", "fixture")
    original_sft_cost = costs(steps)[1] * 85 / steps
    original_sft = {"step": 85, "model_config": CONFIG,
                    "user_config": {"mixture": "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1"},
                    "compute_ledger": {"train_flops": base_flops + original_sft_cost,
                                       "stages": [stage, {
                                           "stage": "sft", "model_tag": "d12_exp48_code_heavy_long_sft",
                                           "step": 85, "flops": original_sft_cost,
                                           "parent": f"base:{BASE_TAG}:5040",
                                           "data": {"sft": {name: f"{name}-fixture" for name in
                                                            ("gsm8k", "mbpp", "tinygsm", "smoltalk")}},
                                       }]}}
    write(base / "chatsft_checkpoints" / "d12_exp48_code_heavy_long_sft" /
          "meta_000085.json", original_sft)
    return runner, work, env, steps, meta


class SftDurationRunnerTests(unittest.TestCase):
    def test_spooled_wrappers_reach_independent_sft(self):
        for exp in RUNNERS:
            with self.subTest(exp=exp), tempfile.TemporaryDirectory() as temp:
                runner, work, env, steps, _meta = fixture(Path(temp), exp)
                self.assertEqual(runner.name, "slurm_script")
                result = run(runner, work, env)
                self.assertEqual(result.returncode, 89, result.stdout + result.stderr)
                self.assertIn("Preflight SFT", result.stdout)
                self.assertIn("Verified base:", result.stdout)
                call = shlex.split(Path(env["CALL_LOG"]).read_text().strip())
                self.assertEqual(call[:3], ["-u", "-m", "scripts.chat_sft"])
                self.assertIn(f"--num-iterations={steps}", call)
                self.assertIn(f"--output-tag=d12_exp{exp}_sft{steps}_sft", call)
                self.assertIn("--source=base", call)
                self.assertIn("--model-step=5040", call)
                self.assertIn("--batch-size=512", call)
                self.assertIn("--device-batch-size=32", call)
                self.assertIn("--mixture=gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1", call)

    def test_missing_data_changed_parent_or_existing_output_stops_startup(self):
        with tempfile.TemporaryDirectory() as temp:
            runner, work, env, _steps, _meta = fixture(Path(temp), 68)
            (Path(env["FIXTURE_BASE"]) / "data/rl/gsm8k/manifest.json").unlink()
            result = run(runner, work, env)
            self.assertIn("Missing required file", result.stderr)
            self.assertFalse(Path(env["CALL_LOG"]).exists())
        with tempfile.TemporaryDirectory() as temp:
            runner, work, env, _steps, _meta = fixture(Path(temp), 68)
            (work / "results/d12_exp68_sft25_sft.json").write_text("{}")
            result = run(runner, work, env)
            self.assertIn("Result already exists", result.stderr)
            self.assertFalse(Path(env["CALL_LOG"]).exists())
        with tempfile.TemporaryDirectory() as temp:
            runner, work, env, _steps, _meta = fixture(Path(temp), 69)
            write(Path(env["FIXTURE_BASE"]) / "data/finemath/manifest.json",
                  {"fingerprint": "changed"})
            result = run(runner, work, env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Changed source: finemath", result.stderr)
            self.assertFalse(Path(env["CALL_LOG"]).exists())

    def test_stage_lineage_and_budget_checks(self):
        with tempfile.TemporaryDirectory() as temp:
            _runner, work, env, steps, base_meta = fixture(Path(temp), 68)
            base, sft_flops, planned, _conservative = costs(steps)
            prefix = "d12_exp68_sft25"
            stages = base_meta["compute_ledger"]["stages"].copy()
            entries = [
                ("sft", f"{prefix}_sft", steps, sft_flops, f"base:{BASE_TAG}:5040", (1, 1, 1)),
                ("math", f"{prefix}_math_rl_30m", 700, planned[0], f"sft:{prefix}_sft:25", (0, 1, 1)),
                ("code", f"{prefix}_code_rl_5m", 150, planned[1], f"rl:{prefix}_math_rl_30m:700", (0, 0, 1)),
                ("final", f"{prefix}_final_math_rl_5m", 125, planned[2], f"rl:{prefix}_code_rl_5m:150", (0, 0, 0)),
            ]
            for kind, tag, step, flops, parent, future in entries:
                stages.append({"stage": "sft" if kind == "sft" else "rl",
                               "model_tag": tag, "step": step,
                               "flops": flops, "parent": parent})
                total = sum(stage["flops"] for stage in stages)
                meta = {"step": step, "model_config": CONFIG,
                        "compute_ledger": {"train_flops": total, "stages": stages.copy()}}
                if kind == "sft":
                    meta["user_config"] = {"num_iterations": 25, "load_optimizer": 1,
                                           "source": "base", "model_tag": BASE_TAG,
                                           "model_step": 5040,
                                           "mixture": "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1"}
                folder = "chatsft_checkpoints" if kind == "sft" else "chatrl_checkpoints"
                checkpoint = Path(env["FIXTURE_BASE"]) / folder / tag
                write(checkpoint / f"model_{step:06d}.pt", "fixture")
                if kind == "sft":
                    write(checkpoint / f"optim_{step:06d}_rank0.pt", "fixture")
                write(checkpoint / f"meta_{step:06d}.json", meta)
                report = json.loads((ROOT / "results/d12_exp48_code_heavy_long_sft.json").read_text())
                report["model"] = f"{'sft' if kind == 'sft' else 'rl'}:{tag}" + (f":{step}" if kind == "sft" else "")
                report["budget"].update(pretrain_flops=base, sft_flops=sft_flops,
                                        rl_flops=total - base - sft_flops, total_flops=total)
                write(work / "results" / f"{tag}.json", report)
                cmd = [sys.executable, "-m", "scripts.exp68_69_budget", "stage",
                       env["FIXTURE_BASE"], str(steps), kind, tag, parent, str(step),
                       *map(str, future)]
                verified = subprocess.run(cmd, cwd=work, env=env, text=True, capture_output=True)
                self.assertEqual(verified.returncode, 0, verified.stderr)
                self.assertEqual(verified.stdout.strip(), str(step))
                if kind == "math":
                    bad = json.loads((checkpoint / f"meta_{step:06d}.json").read_text())
                    bad["compute_ledger"]["stages"][-1]["parent"] = "rl:wrong:1"
                    write(checkpoint / f"meta_{step:06d}.json", bad)
                    rejected = subprocess.run(cmd, cwd=work, env=env, text=True, capture_output=True)
                    self.assertNotEqual(rejected.returncode, 0)
                    self.assertIn("AssertionError", rejected.stderr)
                    near_limit = 2.995e18
                    bad = json.loads((checkpoint / f"meta_{step:06d}.json").read_text())
                    bad["compute_ledger"]["stages"][-1]["parent"] = parent
                    bad["compute_ledger"]["stages"][-1]["flops"] = near_limit - base - sft_flops
                    bad["compute_ledger"]["train_flops"] = near_limit
                    write(checkpoint / f"meta_{step:06d}.json", bad)
                    report["budget"]["total_flops"] = near_limit
                    report["budget"]["rl_flops"] = near_limit - base - sft_flops
                    write(work / "results" / f"{tag}.json", report)
                    blocked = subprocess.run(cmd, cwd=work, env=env, text=True, capture_output=True)
                    self.assertNotEqual(blocked.returncode, 0)
                    self.assertIn("Insufficient remaining training budget", blocked.stderr)
                if kind == "final":
                    bad = json.loads((checkpoint / f"meta_{step:06d}.json").read_text())
                    bad["compute_ledger"]["train_flops"] = 2.99e18
                    write(checkpoint / f"meta_{step:06d}.json", bad)
                    rejected = subprocess.run(cmd, cwd=work, env=env, text=True, capture_output=True)
                    self.assertNotEqual(rejected.returncode, 0)


if __name__ == "__main__":
    unittest.main()
