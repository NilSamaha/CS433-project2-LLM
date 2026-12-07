"""CPU fixtures for Exp73–78 spool startup, parents, lineages and budget guards."""

import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

from scripts.exp73_78_budget import BASE_48, CODE_69, SPECS, costs
from tests.test_exp34_49_53_runners import ROOT, run, setup_shell, write

RUNNERS = {73: "exp73_sft40.sh", 74: "exp74_sft60.sh", 75: "exp75_sft70.sh",
           76: "exp76_exp69_more_code.sh", 77: "exp77_sft50.sh", 78: "exp78_sft50.sh"}
REFERENCES = (
    "d12_exp48_code_heavy_long_sft", "d12_exp69_sft50_sft",
    "d12_exp69_sft50_math_rl_30m", CODE_69,
    "d12_exp61_code_heavy_7000_base", "d12_exp61_code_heavy_7000_sft",
    "d12_exp61_code_heavy_7000_math_rl_30m",
    "d12_exp61_code_heavy_7000_code_rl_5m",
    "d10_exp66_code_heavy_compute_matched_base",
    "d10_exp66_code_heavy_compute_matched_sft",
    "d10_exp66_code_heavy_compute_matched_math_rl_30m",
    "d10_exp66_code_heavy_compute_matched_code_rl_5m",
)


def budget(tag):
    return json.loads((ROOT / "results" / f"{tag}.json").read_text())["budget"]


def fixture(root, exp):
    common = "exp76_rl_common.sh" if exp == 76 else "exp73_78_sft_common.sh"
    runner, work, env = setup_shell(root, RUNNERS[exp], common, spool=True)
    write(work / "scripts" / "exp73_78_budget.py",
          (ROOT / "scripts" / "exp73_78_budget.py").read_text())
    for tag in REFERENCES:
        write(work / "results" / f"{tag}.json", (ROOT / "results" / f"{tag}.json").read_text())
    base_dir = Path(env["FIXTURE_BASE"])
    for source in ("finemath", "codeparrot"):
        write(base_dir / "data" / source / "manifest.json",
              {"fingerprint": f"{source}-fixture"})
    for source in ("gsm8k", "mbpp", "tinygsm", "smoltalk"):
        write(base_dir / "data" / "sft" / source / "manifest.json", "{}")
        write(base_dir / "data" / "sft" / source / "train.jsonl", "{}\n")
    for source in ("gsm8k", "tinygsm", "mbpp"):
        write(base_dir / "data" / "rl" / source / "manifest.json", "{}")
        write(base_dir / "data" / "rl" / source / "train.jsonl", "{}\n")
    for path in ("tokenizer/tokenizer.pkl", "tokenizer/token_bytes.pt"):
        write(base_dir / path, "fixture")
    if exp == 76:
        base = budget("d12_exp48_code_heavy_long_sft")["pretrain_flops"]
        sft = budget("d12_exp69_sft50_sft")["sft_flops"]
        math = budget("d12_exp69_sft50_math_rl_30m")["rl_flops"]
        code = budget(CODE_69)["rl_flops"] - math
        stages = [
            {"stage": "base_train", "model_tag": BASE_48, "step": 5040, "flops": base},
            {"stage": "sft", "model_tag": "d12_exp69_sft50_sft", "step": 50,
             "parent": f"base:{BASE_48}:5040", "flops": sft},
            {"stage": "rl", "model_tag": "d12_exp69_sft50_math_rl_30m", "step": 700,
             "parent": "sft:d12_exp69_sft50_sft:50", "flops": math},
            {"stage": "rl", "model_tag": CODE_69, "step": 150,
             "parent": "rl:d12_exp69_sft50_math_rl_30m:700", "flops": code},
        ]
        checkpoint = base_dir / "chatrl_checkpoints" / CODE_69
        write(checkpoint / "model_000150.pt", "fixture")
        write(checkpoint / "meta_000150.json", {
            "step": 150,
            "model_config": {"n_layer": 12, "n_embd": 768, "n_head": 6,
                             "sequence_len": 1024, "window_pattern": "L"},
            "compute_ledger": {"train_flops": sum(s["flops"] for s in stages),
                               "stages": stages},
        })
    else:
        tag, step, depth, width, _sft_steps, _prefix = SPECS[exp]
        parent_tag = "d12_exp48_code_heavy_long_sft" if tag == BASE_48 else tag
        pre = budget(parent_tag)["pretrain_flops"]
        checkpoint = base_dir / "base_checkpoints" / tag
        write(checkpoint / f"model_{step:06d}.pt", "fixture")
        write(checkpoint / f"optim_{step:06d}_rank0.pt", "fixture")
        write(checkpoint / f"meta_{step:06d}.json", {
            "step": step, "model_config": {"n_layer": depth, "n_embd": width,
                "n_head": width // 128, "sequence_len": 1024, "window_pattern": "L"},
            "batch_size": 512, "device_batch_size": 32,
            "mixture": {"finemath": .3, "codeparrot": .7},
            "compute_ledger": {"train_flops": pre, "stages": [{
                "stage": "base_train", "model_tag": tag, "step": step,
                "flops": pre, "data": {"pretrain": {
                    "finemath": "finemath-fixture", "codeparrot": "codeparrot-fixture"}}}]},
        })
    return runner, work, env


class Exp73_78RunnerTests(unittest.TestCase):
    def test_all_spooled_wrappers_reach_expected_first_stage(self):
        for exp in RUNNERS:
            with self.subTest(exp=exp), tempfile.TemporaryDirectory() as temp:
                runner, work, env = fixture(Path(temp), exp)
                self.assertEqual(runner.name, "slurm_script")
                result = run(runner, work, env)
                self.assertEqual(result.returncode, 89, result.stdout + result.stderr)
                call = shlex.split(Path(env["CALL_LOG"]).read_text().strip())
                if exp == 76:
                    self.assertIn("Verified intermediate rl:" + CODE_69 + ":150", result.stderr)
                    self.assertEqual(call[:3], ["-u", "-m", "scripts.chat_rl"])
                    self.assertIn(f"--model-tag={CODE_69}", call)
                    self.assertIn("--model-step=150", call)
                    self.assertIn("--code-tokens=2500000", call)
                else:
                    tag, step, depth, width, sft_steps, prefix = SPECS[exp]
                    self.assertIn(f"Exp{exp} preflight", result.stdout)
                    self.assertEqual(call[:3], ["-u", "-m", "scripts.chat_sft"])
                    for arg in (f"--model-tag={tag}", f"--model-step={step}",
                                f"--num-iterations={sft_steps}", "--load-optimizer=1",
                                "--batch-size=512",
                                "--device-batch-size=32",
                                "--mixture=gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1",
                                f"--output-tag={prefix}_sft"):
                        self.assertIn(arg, call)

    def test_missing_input_existing_output_and_wrong_parent_stop_startup(self):
        with tempfile.TemporaryDirectory() as temp:
            runner, work, env = fixture(Path(temp), 73)
            (Path(env["FIXTURE_BASE"]) / "data/rl/gsm8k/manifest.json").unlink()
            result = run(runner, work, env)
            self.assertIn("Missing required file", result.stderr)
            self.assertFalse(Path(env["CALL_LOG"]).exists())
        with tempfile.TemporaryDirectory() as temp:
            runner, work, env = fixture(Path(temp), 78)
            write(work / "results/d10_exp78_exp66_sft50_sft.json", "{}")
            result = run(runner, work, env)
            self.assertIn("Result already exists", result.stderr)
            self.assertFalse(Path(env["CALL_LOG"]).exists())
        with tempfile.TemporaryDirectory() as temp:
            runner, work, env = fixture(Path(temp), 76)
            path = Path(env["FIXTURE_BASE"]) / "chatrl_checkpoints" / CODE_69 / "meta_000150.json"
            meta = json.loads(path.read_text())
            meta["compute_ledger"]["stages"][-1]["model_tag"] = "d12_exp69_sft50_final_math_rl_5m"
            write(path, meta)
            result = run(runner, work, env)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(Path(env["CALL_LOG"]).exists())
        with tempfile.TemporaryDirectory() as temp:
            runner, work, env = fixture(Path(temp), 77)
            path = Path(env["FIXTURE_BASE"]) / "base_checkpoints" / SPECS[77][0] / "meta_007000.json"
            meta = json.loads(path.read_text())
            meta["compute_ledger"]["train_flops"] = 2.99e18
            write(path, meta)
            result = run(runner, work, env)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(Path(env["CALL_LOG"]).exists())

    def test_guarded_exp77_stays_under_strict_cap(self):
        parent, sft, planned, conservative = costs(77)
        self.assertLess(parent + sft + 1.2 * sum(conservative), 3e18)
        self.assertGreater(3e18 - (parent + sft + 1.2 * sum(conservative)), 9e16)
        self.assertEqual(len(planned), 2)

    def test_sft_stage_requires_correct_parent_and_ledger(self):
        with tempfile.TemporaryDirectory() as temp:
            _runner, work, env = fixture(Path(temp), 78)
            base_tag, base_step, depth, width, steps, prefix = SPECS[78]
            parent, sft, _planned, _conservative = costs(78)
            tag = prefix + "_sft"
            checkpoint = Path(env["FIXTURE_BASE"]) / "chatsft_checkpoints" / tag
            write(checkpoint / "model_000050.pt", "fixture")
            write(checkpoint / "optim_000050_rank0.pt", "fixture")
            base_stage = json.loads((Path(env["FIXTURE_BASE"]) / "base_checkpoints" /
                                     base_tag / f"meta_{base_step:06d}.json").read_text())["compute_ledger"]["stages"][0]
            meta = {"step": 50, "model_config": {"n_layer": depth, "n_embd": width,
                    "n_head": 5, "sequence_len": 1024, "window_pattern": "L"},
                    "user_config": {"num_iterations": 50, "load_optimizer": 1,
                        "source": "base", "model_tag": base_tag, "model_step": base_step,
                        "mixture": "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1"},
                    "compute_ledger": {"train_flops": parent + sft, "stages": [base_stage,
                        {"stage": "sft", "model_tag": tag, "step": 50, "flops": sft,
                         "parent": f"base:{base_tag}:{base_step}"}]}}
            write(checkpoint / "meta_000050.json", meta)
            result = json.loads((ROOT / "results" / "d10_exp66_code_heavy_compute_matched_sft.json").read_text())
            result["model"] = f"sft:{tag}:50"
            result["budget"].update(pretrain_flops=parent, sft_flops=sft,
                                    rl_flops=0.0, total_flops=parent + sft)
            write(work / "results" / f"{tag}.json", result)
            cmd = [sys.executable, "-m", "scripts.exp73_78_budget", "stage", "78",
                   env["FIXTURE_BASE"], "sft", tag, f"base:{base_tag}:{base_step}", "50"]
            passed = subprocess.run(cmd, cwd=work, env=env, text=True, capture_output=True)
            self.assertEqual(passed.returncode, 0, passed.stderr)
            self.assertEqual(passed.stdout.strip(), "50")
            meta["compute_ledger"]["stages"][-1]["parent"] = "base:wrong:7894"
            write(checkpoint / "meta_000050.json", meta)
            rejected = subprocess.run(cmd, cwd=work, env=env, text=True, capture_output=True)
            self.assertNotEqual(rejected.returncode, 0)

    def test_exp76_output_inherits_intermediate_ledger(self):
        with tempfile.TemporaryDirectory() as temp:
            _runner, work, env = fixture(Path(temp), 76)
            parent_path = Path(env["FIXTURE_BASE"]) / "chatrl_checkpoints" / CODE_69 / "meta_000150.json"
            parent = json.loads(parent_path.read_text())
            parent_total, _sft, planned, _conservative = costs(76)
            tag = "d12_exp76_exp69_code_rl_2p5m"
            stage = {"stage": "rl", "model_tag": tag, "step": 80,
                     "parent": f"rl:{CODE_69}:150", "flops": planned[0]}
            output = Path(env["FIXTURE_BASE"]) / "chatrl_checkpoints" / tag
            write(output / "model_000080.pt", "fixture")
            meta = {"step": 80, "model_config": parent["model_config"],
                    "compute_ledger": {"train_flops": parent_total + planned[0],
                                       "stages": parent["compute_ledger"]["stages"] + [stage]}}
            write(output / "meta_000080.json", meta)
            result = json.loads((ROOT / "results" / f"{CODE_69}.json").read_text())
            result["model"] = f"rl:{tag}"
            result["budget"]["rl_flops"] += planned[0]
            result["budget"]["total_flops"] += planned[0]
            write(work / "results" / f"{tag}.json", result)
            cmd = [sys.executable, "-m", "scripts.exp73_78_budget", "stage", "76",
                   env["FIXTURE_BASE"], "code", tag, f"rl:{CODE_69}:150", "any"]
            passed = subprocess.run(cmd, cwd=work, env=env, text=True, capture_output=True)
            self.assertEqual(passed.returncode, 0, passed.stderr)
            meta["compute_ledger"]["stages"][-1]["parent"] = "rl:d12_exp69_sft50_final_math_rl_5m:151"
            write(output / "meta_000080.json", meta)
            rejected = subprocess.run(cmd, cwd=work, env=env, text=True, capture_output=True)
            self.assertNotEqual(rejected.returncode, 0)


if __name__ == "__main__":
    unittest.main()
