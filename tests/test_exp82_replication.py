"""Focused seed, reference, Slurm-spool and ledger checks for Exp82."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch

from nanochat.pretrain_seed import apply_initialization_seed
from scripts import exp82_replication as exp82


ROOT = Path(__file__).resolve().parents[1]


def write(path, contents="fixture"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents if isinstance(contents, str) else json.dumps(contents), encoding="utf-8")


class Exp82Tests(unittest.TestCase):
    def test_original_seed_path_is_untouched_and_123_changes_initialization(self):
        torch.manual_seed(42)
        original = torch.get_rng_state().clone()
        self.assertFalse(apply_initialization_seed(42, "cpu"))
        self.assertTrue(torch.equal(original, torch.get_rng_state()))
        self.assertTrue(apply_initialization_seed(123, "cpu"))
        first = torch.randn(32)
        self.assertTrue(apply_initialization_seed(123, "cpu"))
        self.assertTrue(torch.equal(first, torch.randn(32)))
        torch.manual_seed(42)
        self.assertFalse(torch.equal(first, torch.randn(32)))
        with self.assertRaises(ValueError):
            apply_initialization_seed(-1, "cpu")

    def test_official_plan_and_reference_results(self):
        with patch.dict(os.environ, {}, clear=False):
            base, sft, planned, observed = exp82.preflight()
        self.assertEqual(base, 2044834974510612480)
        self.assertEqual(sft, 20286061255065600)
        self.assertLess(base + sft + 1.2 * sum(observed), 3e18)
        self.assertEqual(len(planned), 2)

    def test_copied_slurm_script_checks_real_paths_and_overwrite_guards(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            work = root / "work"
            spool = root / "var/spool/slurmd/job123/slurm_script"
            spool.parent.mkdir(parents=True)
            work.mkdir()
            shutil.copyfile(ROOT / "runs/exp82_exp69_seed_replication.sh", spool)
            write(work / "README.md")
            write(work / "scripts/exp82_replication.py")
            write(work / "configs/mixtures/exp20_code_heavy.json")
            for tag in ("exp34_sft_token_census", "d12_exp48_code_heavy_long_sft",
                        "d12_exp48_code_heavy_long_rl", "d12_exp69_sft50_sft",
                        "d12_exp69_sft50_math_rl_30m", "d12_exp69_sft50_code_rl_5m"):
                write(work / "results" / f"{tag}.json")
            for name in ("math_val", "code_val"):
                write(work / "data/val" / f"{name}.jsonl")
            base = root / "nanochat"
            for name in ("tokenizer.pkl", "token_bytes.pt"):
                write(base / "tokenizer" / name)
            for source in ("finemath", "codeparrot"):
                write(base / "data" / source / "manifest.json")
            for source in ("gsm8k", "mbpp", "tinygsm", "smoltalk"):
                write(base / "data/sft" / source / "manifest.json")
                write(base / "data/sft" / source / "train.jsonl")
            for source in ("gsm8k", "tinygsm", "mbpp"):
                write(base / "data/rl" / source / "manifest.json")
                write(base / "data/rl" / source / "train.jsonl")
            for folder, tag, step in (
                ("base_checkpoints", "d12_exp48_code_heavy_long_base", 5040),
                ("chatsft_checkpoints", "d12_exp48_code_heavy_long_sft", 85),
                ("chatsft_checkpoints", "d12_exp69_sft50_sft", 50),
                ("chatrl_checkpoints", "d12_exp69_sft50_math_rl_30m", 757),
                ("chatrl_checkpoints", "d12_exp69_sft50_code_rl_5m", 105),
            ):
                directory = base / folder / tag
                write(directory / f"model_{step:06d}.pt")
                write(directory / f"meta_{step:06d}.json")
            write(base / "base_checkpoints/d12_exp48_code_heavy_long_base/optim_005040_rank0.pt")
            activate = root / "home/projects/CS433-project2-LLM/.venv/bin/activate"
            write(activate, "# isolated test environment\n")
            env = dict(os.environ, HOME=str(root / "home"), SLURM_JOB_ID="123",
                       SLURM_SUBMIT_DIR=str(work), EXP82_STARTUP_CHECK_ONLY="1",
                       EXP82_TEST_BASE_DIR=str(base))

            def run():
                return subprocess.run(["bash", str(spool)], cwd=work, env=env,
                                      text=True, capture_output=True)

            result = run()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("required-file and overwrite guards passed", result.stdout)
            (base / "data/rl/mbpp/train.jsonl").unlink()
            self.assertIn("Missing required file", run().stderr)
            write(base / "data/rl/mbpp/train.jsonl")
            write(work / "results/d12_exp82_seed123_base.json")
            self.assertIn("Result already exists", run().stderr)
            (work / "results/d12_exp82_seed123_base.json").unlink()
            (base / "base_checkpoints/d12_exp82_seed123_base").mkdir()
            self.assertIn("Checkpoint target already exists", run().stderr)

    def test_base_stage_requires_seed_lineage_and_packed_source_totals(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base, _, _, _ = exp82.costs()
            stage = {"stage": "base_train", "model_tag": exp82.BASE, "step": 5040,
                     "flops": base, "data": {"pretrain": {"finemath": "fm", "codeparrot": "cp"}}}
            meta = {"step": 5040, "model_config": {"n_layer": 12, "n_embd": 768,
                    "sequence_len": 1024, "n_head": 6, "window_pattern": "L"},
                    "user_config": {"init_seed": 123, "init_from": None, "num_iterations": 5040,
                                    "batch_size": 512, "device_batch_size": 32},
                    "dataloader_state_dict": {"packed_tokens": {
                        "finemath": 792723456, "codeparrot": 1849688064}, "sources": {}},
                    "compute_ledger": {"stages": [stage], "train_flops": base}}
            folder = root / "base_checkpoints" / exp82.BASE
            write(folder / "model_005040.pt")
            write(folder / "meta_005040.json", meta)
            for name, fingerprint in (("finemath", "fm"), ("codeparrot", "cp")):
                write(root / "data" / name / "manifest.json", {"fingerprint": fingerprint})
            official = {"model": f"base:{exp82.BASE}:5040", "suite": "data/val",
                        "config": exp82.OFFICIAL_CONFIG,
                        "summary": {"num_problems": 638},
                        "budget": {"within_budget": True, "pretrain_flops": base,
                                   "sft_flops": 0, "rl_flops": 0, "total_flops": base}}
            original = exp82.official_result
            with patch.object(exp82, "official_result", side_effect=lambda tag, source, step=None:
                              official if tag == exp82.BASE else original(tag, source, step)):
                self.assertEqual(exp82.verify_stage(root, "base"), 5040)
                meta["user_config"]["init_seed"] = 42
                write(folder / "meta_005040.json", meta)
                with self.assertRaises(AssertionError):
                    exp82.verify_stage(root, "base")

    def test_historical_reference_checks_metadata_and_parent_chain(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base_cost, sft50, _, _ = exp82.costs()
            result = lambda tag: exp82.official_result(tag, "sft" if tag.endswith("_sft") else "rl",
                                                       (50 if "exp69" in tag else 85)
                                                       if tag.endswith("_sft") else None)["budget"]["total_flops"]
            sft85_cost = result("d12_exp48_code_heavy_long_sft") - base_cost
            sft69_total = result("d12_exp69_sft50_sft")
            math69_total = result("d12_exp69_sft50_math_rl_30m")
            code69_total = result("d12_exp69_sft50_code_rl_5m")
            math48_total = result("d12_exp48_code_heavy_long_rl")
            cfg = {"n_layer": 12, "n_embd": 768, "sequence_len": 1024,
                   "n_head": 6, "window_pattern": "L"}
            pretrain_data = {"pretrain": {"finemath": "fm", "codeparrot": "cp"}}
            sft_data = {"sft": {name: name for name in exp82.SOURCES["sft"]}}
            base_stage = {"uid": "original-base", "stage": "base_train", "model_tag": exp82.REFERENCE[0][1],
                          "step": 5040, "flops": base_cost, "init_from": None, "data": pretrain_data}
            base_user = {"depth": 12, "aspect_ratio": 64, "head_dim": 128,
                         "max_seq_len": 1024, "num_iterations": 5040}
            sft_user = {"source": "base", "model_tag": exp82.REFERENCE[0][1],
                        "model_step": 5040, "batch_size": 512, "device_batch_size": 32,
                        "mixture": exp82.MIXTURE, "load_optimizer": 1}

            def stage(uid, kind, tag, step, flops, parent, data):
                return {"uid": uid, "stage": kind, "model_tag": tag, "step": step,
                        "flops": flops, "parent": parent, "data": data}

            def save(kind, tag, step, stages, user=None, **extra):
                path = root / exp82.FOLDERS[kind] / tag
                write(path / f"model_{step:06d}.pt")
                write(path / f"meta_{step:06d}.json", {
                    "step": step, "model_config": cfg,
                    "compute_ledger": {"stages": stages, "train_flops": sum(s["flops"] for s in stages)},
                    **({"user_config": user} if user is not None else {}), **extra})
                return path

            base_dir = save("base", exp82.REFERENCE[0][1], 5040, [base_stage],
                            base_user, batch_size=512, device_batch_size=32,
                            mixture={"finemath": .3, "codeparrot": .7})
            write(base_dir / "optim_005040_rank0.pt")
            sft48 = stage("sft48", "sft", exp82.REFERENCE[1][1], 85, sft85_cost,
                          f"base:{exp82.REFERENCE[0][1]}:5040", sft_data)
            save("sft", exp82.REFERENCE[1][1], 85, [base_stage, sft48],
                 {**sft_user, "num_iterations": -1})
            sft69 = stage("sft69", "sft", exp82.REFERENCE[2][1], 50, sft50,
                          f"base:{exp82.REFERENCE[0][1]}:5040", sft_data)
            save("sft", exp82.REFERENCE[2][1], 50, [base_stage, sft69],
                 {**sft_user, "num_iterations": 50})
            math69 = stage("math69", "rl", exp82.REFERENCE[3][1], 757,
                           math69_total - sft69_total,
                           f"sft:{exp82.REFERENCE[2][1]}:50", {"rl": {"gsm8k": "gsm8k-rl"}})
            save("rl", exp82.REFERENCE[3][1], 757, [base_stage, sft69, math69])
            code69 = stage("code69", "rl", exp82.REFERENCE[4][1], 105,
                           code69_total - math69_total,
                           f"rl:{exp82.REFERENCE[3][1]}:757",
                           {"rl": {"tinygsm": "tinygsm-rl", "mbpp": "mbpp-rl"}})
            code_dir = save("rl", exp82.REFERENCE[4][1], 105,
                            [base_stage, sft69, math69, code69])
            math48 = stage("math48", "rl", "d12_exp48_code_heavy_long_rl", 600,
                           math48_total - result("d12_exp48_code_heavy_long_sft"),
                           f"sft:{exp82.REFERENCE[1][1]}:85", {"rl": {"gsm8k": "gsm8k-rl"}})
            save("rl", "d12_exp48_code_heavy_long_rl", 600,
                 [base_stage, sft48, math48])
            for kind, names in exp82.SOURCES.items():
                for name in names:
                    fingerprint = ("fm" if name == "finemath" else "cp" if name == "codeparrot"
                                   else name if kind == "sft" else f"{name}-rl")
                    folder = root / "data" / (name if kind == "pretrain" else f"{kind}/{name}")
                    write(folder / "manifest.json", {"fingerprint": fingerprint})
            tokenizer = root / "tokenizer/tokenizer.pkl"
            write(tokenizer, "fixture-tokenizer")
            write(root / "tokenizer/token_bytes.pt")
            digest = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
            original_read = exp82.read_json

            def fixture_read(path):
                if str(path).endswith("results/exp34_sft_token_census.json"):
                    return {"tokenizer_sha256": digest}
                return original_read(path)

            with patch.object(exp82, "read_json", side_effect=fixture_read):
                exp82.reference(root)
                bad = json.loads((code_dir / "meta_000105.json").read_text())
                bad["compute_ledger"]["stages"][-1]["parent"] = "rl:wrong:1"
                write(code_dir / "meta_000105.json", bad)
                with self.assertRaises(AssertionError):
                    exp82.reference(root)


if __name__ == "__main__":
    unittest.main()
