"""Exercise the Slurm RL runner startup path with isolated checkpoint fixtures."""

import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNERS = {
    29: ("exp20", 20_000_000),
    30: ("exp20", 100_000_000),
    31: ("exp05", 100_000_000),
    32: ("exp20", 50_000_000),
    33: ("exp05", 50_000_000),
}


def fixture(exp, directory):
    root = Path(directory)
    script = next((ROOT / "runs").glob(f"exp{exp}_*.sh")).read_text()
    original = 'export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"'
    assert script.count(original) == 1
    script = script.replace(original, 'export NANOCHAT_BASE_DIR="$FIXTURE_BASE"')
    runner = root / "runner.sh"
    runner.write_text(script)

    parent = RUNNERS[exp][0]
    parent_tag = "d12_exp20_code_heavy" if parent == "exp20" else "d12_exp05_specialized"
    source = root / "nanochat" / "chatsft_checkpoints" / parent_tag
    source.mkdir(parents=True)
    (source / "model_000085.pt").write_bytes(b"fixture")
    parent_budget = json.loads((ROOT / "results" / f"{parent_tag}.json").read_text())["budget"]
    meta = {
        "step": 85,
        "model_config": {"n_layer": 12, "n_embd": 768, "sequence_len": 1024},
        "compute_ledger": {
            "train_flops": parent_budget["total_flops"],
            "stages": [{"stage": "base_train"}, {"stage": "sft", "step": 85}],
        },
    }
    (source / "meta_000085.json").write_text(json.dumps(meta))
    rl_data = root / "nanochat" / "data" / "rl" / "gsm8k"
    rl_data.mkdir(parents=True)
    (rl_data / "manifest.json").write_text("{}")
    (rl_data / "train.jsonl").write_text("{}\n")

    activate = root / "home" / "projects" / "CS433-project2-LLM" / ".venv" / "bin" / "activate"
    activate.parent.mkdir(parents=True)
    activate.write_text('export PATH="$FAKEBIN:$PATH"\n')
    fakebin = root / "fakebin"
    fakebin.mkdir()
    python = fakebin / "python"
    python.write_text(
        '#!/bin/sh\n'
        'if [ "$1" = "-u" ]; then\n'
        '    printf "%s\\n" "$*" >> "$CALL_LOG"\n'
        '    exit 0\n'
        'fi\n'
        'exec "$REAL_PYTHON" "$@"\n'
    )
    python.chmod(0o755)
    work = root / "work"
    work.mkdir()
    calls = root / "calls.txt"
    env = dict(
        os.environ,
        HOME=str(root / "home"),
        SLURM_SUBMIT_DIR=str(work),
        FIXTURE_BASE=str(root / "nanochat"),
        FAKEBIN=str(fakebin),
        CALL_LOG=str(calls),
        REAL_PYTHON=sys.executable,
    )
    return runner, source, rl_data, work, calls, env


def run_fixture(runner, work, env):
    return subprocess.run(["bash", str(runner)], cwd=work, env=env, text=True, capture_output=True)


class RLRunnerStartupTests(unittest.TestCase):
    def test_all_five_startup_paths_reach_training_and_evaluation(self):
        for exp, (parent, tokens) in RUNNERS.items():
            with self.subTest(exp=exp), tempfile.TemporaryDirectory(prefix="cs433-rl-runner-") as directory:
                runner, _source, _data, work, calls, env = fixture(exp, directory)
                result = run_fixture(runner, work, env)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("Verified SFT step 85 and parent ledger", result.stdout)
                commands = [shlex.split(line) for line in calls.read_text().splitlines()]
                self.assertEqual(len(commands), 2)
                self.assertEqual(commands[0][:3], ["-u", "-m", "scripts.chat_rl"])
                self.assertEqual(commands[1][:3], ["-u", "-m", "scripts.evaluate"])
                self.assertNotIn("+", commands[0])
                self.assertIn("--source=sft", commands[0])
                self.assertIn("--model-step=85", commands[0])
                self.assertIn(f"--math-tokens={tokens}", commands[0])
                self.assertIn("--code-tokens=0", commands[0])
                tag = "d12_exp20_code_heavy" if parent == "exp20" else "d12_exp05_specialized"
                self.assertIn(f"--model-tag={tag}", commands[0])

    def test_missing_required_files_fail_before_training(self):
        files = ("model_000085.pt", "meta_000085.json", "manifest.json", "train.jsonl")
        for name in files:
            with self.subTest(file=name), tempfile.TemporaryDirectory(prefix="cs433-rl-missing-") as directory:
                runner, source, data, work, calls, env = fixture(29, directory)
                path = (source if name.startswith(("model_", "meta_")) else data) / name
                path.unlink()
                result = run_fixture(runner, work, env)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"Missing required file: {path}", result.stderr)
                self.assertFalse(calls.exists())

    def test_wrong_parent_ledger_and_existing_output_fail_before_training(self):
        with tempfile.TemporaryDirectory(prefix="cs433-rl-ledger-") as directory:
            runner, source, _data, work, calls, env = fixture(29, directory)
            meta_path = source / "meta_000085.json"
            meta = json.loads(meta_path.read_text())
            meta["compute_ledger"]["train_flops"] = 0
            meta_path.write_text(json.dumps(meta))
            result = run_fixture(runner, work, env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("AssertionError", result.stderr)
            self.assertFalse(calls.exists())

        with tempfile.TemporaryDirectory(prefix="cs433-rl-existing-") as directory:
            runner, _source, _data, work, calls, env = fixture(29, directory)
            (Path(env["FIXTURE_BASE"]) / "chatrl_checkpoints" / "d12_exp29_exp20_math_rl_20m").mkdir(parents=True)
            result = run_fixture(runner, work, env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Checkpoint target already exists", result.stderr)
            self.assertFalse(calls.exists())


if __name__ == "__main__":
    unittest.main()
