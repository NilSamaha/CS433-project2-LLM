"""Run new Slurm startup guards against isolated files, stopping before GPU work."""

import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SFT_RUNNERS = {"Exp34A": "exp34a_token_balanced.sh",
               "Exp34B": "exp34b_token_balanced.sh",
               "Exp34Control": "exp34control_token_balanced.sh"}
RL_RUNNERS = {
    49: ("exp49_exp40_code_rl_2p5m.sh", "rl", "d12_exp40_exp20_math_rl_30m", 0, 2_500_000),
    50: ("exp50_exp40_code_rl_10m.sh", "rl", "d12_exp40_exp20_math_rl_30m", 0, 10_000_000),
    51: ("exp51_exp40_code_rl_20m.sh", "rl", "d12_exp40_exp20_math_rl_30m", 0, 20_000_000),
    52: ("exp52_exp46_math_rl_5m.sh", "rl", "d12_exp46_exp40_code_rl_5m", 5_000_000, 0),
    53: ("exp53_exp20_mixed_rl_35m.sh", "sft", "d12_exp20_code_heavy", 30_000_000, 5_000_000),
    54: ("exp54_exp52_code_rl_2p5m.sh", "rl", "d12_exp52_exp46_math_rl_5m", 0, 2_500_000),
    55: ("exp55_exp52_code_rl_5m.sh", "rl", "d12_exp52_exp46_math_rl_5m", 0, 5_000_000),
    56: ("exp56_exp52_math_rl_10m.sh", "rl", "d12_exp52_exp46_math_rl_5m", 10_000_000, 0),
    57: ("exp57_exp46_math_rl_10m.sh", "rl", "d12_exp46_exp40_code_rl_5m", 10_000_000, 0),
    58: ("exp58_exp48_code_rl_5m.sh", "rl", "d12_exp48_code_heavy_long_rl", 0, 5_000_000),
    59: ("exp59_exp58_math_rl_5m.sh", "rl", "d12_exp58_exp48_code_rl_5m", 5_000_000, 0),
}


def write(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents if isinstance(contents, str) else json.dumps(contents), encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup_shell(root, runner_name, common_name, *, spool=False):
    work = root / "work"
    work.mkdir()
    (work / "results").mkdir()
    write(work / "README.md", "fixture repository")
    runs = work / "runs"
    runs.mkdir()
    if spool:
        wrapper = root / "var" / "spool" / "slurmd" / "job5220297" / "slurm_script"
        wrapper.parent.mkdir(parents=True)
    else:
        wrapper = runs / runner_name
    shutil.copyfile(ROOT / "runs" / runner_name, wrapper)
    common = (ROOT / "runs" / common_name).read_text()
    original = 'export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"'
    assert common.count(original) == 1
    write(runs / common_name, common.replace(original, 'export NANOCHAT_BASE_DIR="$FIXTURE_BASE"'))
    activate = root / "home" / "projects" / "CS433-project2-LLM" / ".venv" / "bin" / "activate"
    write(activate, 'export PATH="$FAKEBIN:$PATH"\n')
    fakebin = root / "fakebin"
    python = fakebin / "python"
    write(python, '#!/bin/sh\n'
          'if [ "$1" = "-u" ]; then printf "%s\\n" "$*" >> "$CALL_LOG"; exit 89; fi\n'
          'exec "$REAL_PYTHON" "$@"\n')
    python.chmod(0o755)
    env = dict(os.environ, HOME=str(root / "home"), FIXTURE_BASE=str(root / "nanochat"),
               FAKEBIN=str(fakebin), REAL_PYTHON=sys.executable,
               CALL_LOG=str(root / "calls.txt"), SLURM_SUBMIT_DIR=str(work),
               PYTHONPATH=str(ROOT))
    if spool:
        env["SLURM_JOB_ID"] = "5220297"
    else:
        env.pop("SLURM_JOB_ID", None)
    return wrapper, work, env


def run(runner, work, env):
    return subprocess.run(["bash", str(runner)], cwd=work, env=env, text=True,
                          capture_output=True)


def setup_sft(root, name, *, spool=False):
    runner, work, env = setup_shell(root, SFT_RUNNERS[name], "exp34_sft_rl_common.sh",
                                    spool=spool)
    result = json.loads((ROOT / "results" / "d12_exp20_code_heavy.json").read_text())
    write(work / "results" / "d12_exp20_code_heavy.json", result)
    checkpoint = root / "nanochat" / "base_checkpoints" / "d12_exp20_code_heavy"
    write(checkpoint / "model_002520.pt", "fixture")
    write(checkpoint / "meta_002520.json", {
        "step": 2520, "model_config": {"n_layer": 12, "n_embd": 768, "sequence_len": 1024},
        "compute_ledger": {"train_flops": result["budget"]["pretrain_flops"],
                           "stages": [{"stage": "base_train", "step": 2520,
                                       "model_tag": "d12_exp20_code_heavy"}]},
    })
    census = json.loads((ROOT / "results" / "exp34_sft_token_census.json").read_text())
    plan = json.loads((ROOT / "results" / "exp34_sft_feasibility.json").read_text())
    tokenizer = root / "nanochat" / "tokenizer" / "tokenizer.pkl"
    write(tokenizer, "fixture-tokenizer")
    write(tokenizer.parent / "token_bytes.pt", "fixture")
    census["tokenizer_sha256"] = sha(tokenizer)
    plan["tokenizer_sha256"] = sha(tokenizer)
    for source, metadata in plan["manifests"].items():
        base = root / "nanochat" / "data" / "sft" / source
        write(base / "manifest.json", {"fingerprint": metadata["fingerprint"],
                                      "counts": {"train": metadata["train_rows"]}})
        train = base / "train.jsonl"
        write(train, "{}\n")
        plan["train_jsonl_sha256"][source] = sha(train)
    census["manifests"] = plan["manifests"]
    census_path = work / "results" / "exp34_sft_token_census.json"
    write(census_path, census)
    plan["census_sha256"] = sha(census_path)
    write(work / "results" / "exp34_sft_feasibility.json", plan)
    rl = root / "nanochat" / "data" / "rl" / "gsm8k"
    write(rl / "manifest.json", "{}")
    write(rl / "train.jsonl", "{}\n")
    return runner, work, env


def setup_rl(root, exp, *, spool=False):
    name, kind, tag, math_tokens, code_tokens = RL_RUNNERS[exp]
    runner, work, env = setup_shell(root, name, "exp49_53_rl_common.sh", spool=spool)
    if tag == "d12_exp58_exp48_code_rl_5m":
        # Exp58 has not run: construct an isolated, internally consistent
        # synthetic official-result fixture for Exp59's parent checks.
        result = json.loads((ROOT / "results" / "d12_exp48_code_heavy_long_rl.json").read_text())
        result["model"] = f"rl:{tag}"
        result["budget"]["rl_flops"] += 5_223_499_812_000_000
        result["budget"]["total_flops"] += 5_223_499_812_000_000
    else:
        result = json.loads((ROOT / "results" / f"{tag}.json").read_text())
    write(work / "results" / f"{tag}.json", result)
    if tag == "d12_exp52_exp46_math_rl_5m":
        write(work / "results" / "d12_exp46_exp40_code_rl_5m.json",
              json.loads((ROOT / "results" / "d12_exp46_exp40_code_rl_5m.json").read_text()))
    if tag == "d12_exp58_exp48_code_rl_5m":
        write(work / "results" / "d12_exp48_code_heavy_long_rl.json",
              json.loads((ROOT / "results" / "d12_exp48_code_heavy_long_rl.json").read_text()))
    checkpoint = root / "nanochat" / ("chatrl_checkpoints" if kind == "rl" else "chatsft_checkpoints") / tag
    step = (714 if tag == "d12_exp40_exp20_math_rl_30m" else 85 if kind == "sft"
            else 231 if tag == "d12_exp52_exp46_math_rl_5m"
            else 240 if tag == "d12_exp48_code_heavy_long_rl"
            else 250 if tag == "d12_exp58_exp48_code_rl_5m" else 220)
    write(checkpoint / f"model_{step:06d}.pt", "fixture")
    budget = result["budget"]
    long_parent = tag in ("d12_exp48_code_heavy_long_rl", "d12_exp58_exp48_code_rl_5m")
    stages = [{"stage": "base_train", "flops": budget["pretrain_flops"],
               **({"model_tag": "d12_exp48_code_heavy_long_base", "step": 5040} if long_parent else {})},
              {"stage": "sft", "flops": budget["sft_flops"], "step": 85,
               "model_tag": "d12_exp48_code_heavy_long_sft" if long_parent else "d12_exp20_code_heavy"}]
    if kind == "rl":
        if tag in ("d12_exp46_exp40_code_rl_5m", "d12_exp52_exp46_math_rl_5m"):
            first = json.loads((ROOT / "results" / "d12_exp40_exp20_math_rl_30m.json").read_text())
            first_rl = first["budget"]["rl_flops"]
            stages.append({"stage": "rl", "flops": first_rl,
                           "model_tag": "d12_exp40_exp20_math_rl_30m", "step": 714})
            second = (json.loads((ROOT / "results" / "d12_exp46_exp40_code_rl_5m.json").read_text())
                      if tag == "d12_exp52_exp46_math_rl_5m" else result)
            stages.append({"stage": "rl", "flops": second["budget"]["rl_flops"] - first_rl,
                           "model_tag": "d12_exp46_exp40_code_rl_5m", "step": 220,
                           "parent": "rl:d12_exp40_exp20_math_rl_30m:714"})
            if tag == "d12_exp52_exp46_math_rl_5m":
                stages.append({"stage": "rl", "flops": budget["rl_flops"] - second["budget"]["rl_flops"],
                               "model_tag": tag, "step": step,
                               "parent": "rl:d12_exp46_exp40_code_rl_5m:220"})
        elif tag == "d12_exp58_exp48_code_rl_5m":
            first = json.loads((ROOT / "results" / "d12_exp48_code_heavy_long_rl.json").read_text())
            first_rl = first["budget"]["rl_flops"]
            stages.append({"stage": "rl", "flops": first_rl,
                           "model_tag": "d12_exp48_code_heavy_long_rl", "step": 240,
                           "parent": "sft:d12_exp48_code_heavy_long_sft:85"})
            stages.append({"stage": "rl", "flops": budget["rl_flops"] - first_rl,
                           "model_tag": tag, "step": step,
                           "parent": "rl:d12_exp48_code_heavy_long_rl:240"})
        elif tag == "d12_exp48_code_heavy_long_rl":
            stages.append({"stage": "rl", "flops": budget["rl_flops"],
                           "model_tag": tag, "step": step,
                           "parent": "sft:d12_exp48_code_heavy_long_sft:85"})
        else:
            stages.append({"stage": "rl", "flops": budget["rl_flops"],
                           "model_tag": tag, "step": step,
                           "parent": "sft:d12_exp20_code_heavy:85"})
    write(checkpoint / f"meta_{step:06d}.json", {
        "model_config": {"n_layer": 12, "n_embd": 768, "sequence_len": 1024},
        "compute_ledger": {"train_flops": budget["total_flops"], "stages": stages},
    })
    if math_tokens:
        rl = root / "nanochat" / "data" / "rl" / "gsm8k"
        write(rl / "manifest.json", "{}")
        write(rl / "train.jsonl", "{}\n")
    if code_tokens:
        for source in ("tinygsm", "mbpp"):
            rl = root / "nanochat" / "data" / "rl" / source
            write(rl / "manifest.json", "{}")
            write(rl / "train.jsonl", "{}\n")
    return runner, work, env


class NewRunnerStartupTests(unittest.TestCase):
    def test_slurm_spool_copies_find_shared_runners_in_submit_repository(self):
        for name in SFT_RUNNERS:
            with self.subTest(candidate=name), tempfile.TemporaryDirectory() as temp:
                runner, work, env = setup_sft(Path(temp), name, spool=True)
                self.assertEqual(runner.name, "slurm_script")
                self.assertNotEqual(runner.parent, work / "runs")
                result = run(runner, work, env)
                self.assertEqual(result.returncode, 89, result.stdout + result.stderr)
                self.assertIn(f"Verified {name}: inventory", result.stdout)
        for exp in RL_RUNNERS:
            with self.subTest(exp=exp), tempfile.TemporaryDirectory() as temp:
                runner, work, env = setup_rl(Path(temp), exp, spool=True)
                self.assertEqual(runner.name, "slurm_script")
                self.assertNotEqual(runner.parent, work / "runs")
                result = run(runner, work, env)
                self.assertEqual(result.returncode, 89, result.stdout + result.stderr)
                self.assertIn("Verified final", result.stdout)

    def test_local_fallback_uses_wrapper_repository(self):
        with tempfile.TemporaryDirectory() as temp:
            runner, work, env = setup_rl(Path(temp), 49)
            env.pop("SLURM_SUBMIT_DIR")
            result = run(runner, work, env)
            self.assertEqual(result.returncode, 89, result.stdout + result.stderr)
            self.assertIn("Verified final", result.stdout)

    def test_spool_copy_rejects_wrong_submit_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            runner, work, env = setup_sft(Path(temp), "Exp34A", spool=True)
            env["SLURM_SUBMIT_DIR"] = str(Path(temp) / "missing-repository")
            result = run(runner, work, env)
            self.assertIn("Invalid repository or missing shared runner", result.stderr)
            self.assertFalse(Path(env["CALL_LOG"]).exists())

    def test_three_sft_paths_reach_training_with_exact_inventory(self):
        for name in SFT_RUNNERS:
            with self.subTest(candidate=name), tempfile.TemporaryDirectory() as temp:
                runner, work, env = setup_sft(Path(temp), name)
                result = run(runner, work, env)
                self.assertEqual(result.returncode, 89, result.stdout + result.stderr)
                self.assertIn(f"Verified {name}: inventory", result.stdout)
                call = shlex.split(Path(env["CALL_LOG"]).read_text().strip())
                self.assertEqual(call[:3], ["-u", "-m", "scripts.chat_sft"])
                self.assertIn(f"--token-balanced-candidate={name}", call)
                self.assertIn("--num-iterations=85", call)
                self.assertNotIn("+", call)

    def test_sft_missing_input_and_existing_output_fail_before_training(self):
        with tempfile.TemporaryDirectory() as temp:
            runner, work, env = setup_sft(Path(temp), "Exp34A")
            (Path(env["FIXTURE_BASE"]) / "base_checkpoints" / "d12_exp20_code_heavy" /
             "model_002520.pt").unlink()
            result = run(runner, work, env)
            self.assertIn("Missing required file", result.stderr)
            self.assertFalse(Path(env["CALL_LOG"]).exists())
        with tempfile.TemporaryDirectory() as temp:
            runner, work, env = setup_sft(Path(temp), "Exp34A")
            (Path(env["FIXTURE_BASE"]) / "chatsft_checkpoints" /
             "d12_exp34a_token_balanced").mkdir(parents=True)
            result = run(runner, work, env)
            self.assertIn("Output already exists", result.stderr)
            self.assertFalse(Path(env["CALL_LOG"]).exists())

    def test_all_rl_paths_reach_training_with_correct_parent_and_budget(self):
        for exp, (_name, kind, tag, math_tokens, code_tokens) in RL_RUNNERS.items():
            with self.subTest(exp=exp), tempfile.TemporaryDirectory() as temp:
                runner, work, env = setup_rl(Path(temp), exp)
                result = run(runner, work, env)
                self.assertEqual(result.returncode, 89, result.stdout + result.stderr)
                self.assertIn(f"Verified final {kind}:{tag}:", result.stdout)
                call = shlex.split(Path(env["CALL_LOG"]).read_text().strip())
                self.assertEqual(call[:3], ["-u", "-m", "scripts.chat_rl"])
                self.assertIn(f"--source={kind}", call)
                self.assertIn(f"--math-tokens={math_tokens}", call)
                self.assertIn(f"--code-tokens={code_tokens}", call)
                if exp in (54, 55, 56):
                    self.assertIn("--model-step=231", call)
                if exp == 58:
                    self.assertIn("--model-step=240", call)
                if exp == 59:
                    self.assertIn("--model-step=250", call)
                self.assertNotIn("+", call)

    def test_exp59_waits_for_verified_exp58_result(self):
        with tempfile.TemporaryDirectory() as temp:
            runner, work, env = setup_rl(Path(temp), 59, spool=True)
            (work / "results" / "d12_exp58_exp48_code_rl_5m.json").unlink()
            result = run(runner, work, env)
            self.assertIn("Missing required file", result.stderr)
            self.assertFalse(Path(env["CALL_LOG"]).exists())

    def test_exp52_parent_step_must_match_its_evaluation_ledger(self):
        with tempfile.TemporaryDirectory() as temp:
            runner, work, env = setup_rl(Path(temp), 54, spool=True)
            meta = (Path(env["FIXTURE_BASE"]) / "chatrl_checkpoints" /
                    "d12_exp52_exp46_math_rl_5m" / "meta_000231.json")
            data = json.loads(meta.read_text())
            data["compute_ledger"]["stages"][-1]["step"] = 230
            write(meta, data)
            result = run(runner, work, env)
            self.assertNotEqual(result.returncode, 89)
            self.assertIn("AssertionError", result.stderr)
            self.assertFalse(Path(env["CALL_LOG"]).exists())

    def test_exp52_parent_inherits_verified_exp46_ledger(self):
        with tempfile.TemporaryDirectory() as temp:
            runner, work, env = setup_rl(Path(temp), 56, spool=True)
            ancestor_result = work / "results" / "d12_exp46_exp40_code_rl_5m.json"
            ancestor = json.loads(ancestor_result.read_text())
            ancestor["budget"]["total_flops"] = 0
            write(ancestor_result, ancestor)
            result = run(runner, work, env)
            self.assertNotEqual(result.returncode, 89)
            self.assertIn("AssertionError", result.stderr)
            self.assertFalse(Path(env["CALL_LOG"]).exists())

    def test_rl_wrong_parent_ledger_and_missing_data_fail_before_training(self):
        with tempfile.TemporaryDirectory() as temp:
            runner, work, env = setup_rl(Path(temp), 52)
            meta = (Path(env["FIXTURE_BASE"]) / "chatrl_checkpoints" /
                    "d12_exp46_exp40_code_rl_5m" / "meta_000220.json")
            data = json.loads(meta.read_text())
            data["compute_ledger"]["train_flops"] = 0
            write(meta, data)
            result = run(runner, work, env)
            self.assertNotEqual(result.returncode, 89)
            self.assertIn("AssertionError", result.stderr)
            self.assertFalse(Path(env["CALL_LOG"]).exists())
        with tempfile.TemporaryDirectory() as temp:
            runner, work, env = setup_rl(Path(temp), 53)
            (Path(env["FIXTURE_BASE"]) / "data" / "rl" / "mbpp" / "manifest.json").unlink()
            result = run(runner, work, env)
            self.assertIn("Missing required file", result.stderr)
            self.assertFalse(Path(env["CALL_LOG"]).exists())


if __name__ == "__main__":
    unittest.main()
