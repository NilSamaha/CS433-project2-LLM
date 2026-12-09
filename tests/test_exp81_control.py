"""Synthetic checks for the optional Exp81 stop, prefix audit and guards."""

import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from nanochat.sft_prefix_audit import PrefixAudit, lr_progress, stop_horizon
from scripts.exp81_control import (BASE_TAG, TAGS, compare_audits, compare_conditions,
                                   parent_provenance, projected_costs, stage_check)


ROOT = Path(__file__).resolve().parents[1]


def audit_fixture(horizon, xy="identical"):
    steps = []
    for step in range(1, 51):
        progress = min(1.0, (step * 16 + 1) / (horizon * 16))
        lrm = 1.0 if progress <= 0.5 else 2 * (1 - progress)
        boundary_progress = min(1.0, step / horizon)
        boundary = 1.0 if boundary_progress <= 0.5 else 2 * (1 - boundary_progress)
        steps.append({"step": step, "xy_sha256": f"{xy}-{step}",
                      "applied_lr_multiplier": lrm, "applied_group_lrs": [0.02 * lrm],
                      "theoretical_boundary_lr_multiplier": boundary,
                      "muon_momentum": 0.9})
    return {"model_tag": f"synthetic-{horizon}", "parent": "base:parent:5040",
            "data_fingerprints": {"gsm8k": "same"}, "rng_seed": 42, "seed": 42,
            "stop_iterations": 50, "schedule_iterations": horizon,
            "grad_accum_steps": 16, "optimizer_updates": 50,
            "consumed_microbatches": 800, "prefetched_unconsumed_microbatches": 1,
            "xy_prefix_sha256": xy,
            "sample_multiplicities_sha256": "same", "source_examples": {"gsm8k": 800},
            "source_rendered_tokens": {"gsm8k": 8000},
            "source_supervised_tokens": {"gsm8k": 1600},
            "target_slots": 8000, "supervised_targets": 1600,
            "nonloss_targets_including_padding": 6400,
            "initial_lrs": [0.02], "optimizer_kinds": ["muon"],
            "rng_state_sha256": "same", "steps": steps,
            "last_applied_lr_multiplier": steps[-1]["applied_lr_multiplier"],
            "checkpoint_boundary_lr_multiplier": steps[-1]["theoretical_boundary_lr_multiplier"]}


class Exp81ControlsTests(unittest.TestCase):
    def test_stop_and_schedule_boundaries(self):
        self.assertEqual(stop_horizon(-1, None), -1)  # original one-pass behavior
        self.assertEqual(stop_horizon(50, None), 50)
        self.assertEqual(stop_horizon(85, 50), 50)
        for bad in (0, 86):
            with self.assertRaises(ValueError):
                stop_horizon(85, bad)
        self.assertEqual(lr_progress(800, 85, 16), 800 / 1360)
        self.assertEqual(lr_progress(800, 50, 16), 1.0)
        self.assertLess(lr_progress(801, 85, 16), 1.0)

    def test_training_loop_prefetch_stops_after_exactly_50_updates(self):
        # Mirrors the trainer's initial prefetch and one next(loader) per
        # consumed microbatch; the 801st batch is fetched but never trained.
        for horizon in (50, 85):
            stop = stop_horizon(horizon, 50)
            fetched = 0
            last_step = False
            def next_batch():
                nonlocal fetched, last_step
                fetched += 1
                if fetched >= stop * 16:
                    last_step = True
                return fetched
            batch = next_batch()
            updates, used = 0, []
            while not last_step:
                for _ in range(16):
                    used.append(batch)
                    batch = next_batch()
                updates += 1
            self.assertEqual((updates, len(used), used[-1], fetched), (50, 800, 800, 801))

    def test_official_planner_and_observed_rl_headroom(self):
        costs = projected_costs()
        self.assertLess(costs["model_with_margin"], 3e18)
        self.assertGreater(costs["rl_observed_exp69"], costs["rl_plan"])
        self.assertAlmostEqual(costs["incremental_exploration_two_sft_rl_runs"],
                               2 * (costs["sft_50"] + costs["rl_observed_exp69"]))

    def test_audit_excludes_prefetched_microbatch_and_hashes_masks(self):
        def make():
            audit = PrefixAudit(85, 1, 2)
            audit.initial_lrs = [0.1]
            x = torch.tensor([[1, 2]], dtype=torch.int32)
            y = torch.tensor([[-1, 2]], dtype=torch.int64)
            audit.enqueue([("gsm8k", "gsm8k:7", 2, 1)])
            audit.consume(x, y)
            audit.enqueue([("mbpp", "mbpp:1", 2, 1)])
            audit.consume(x, y)
            audit.record_applied_lr(1, 1.0, 0.85, [{"lr": 0.1}], 1.0)
            audit.finish_step(1)
            audit.enqueue([("unused", "unused:0", 2, 1)])
            return audit
        first, second = make().summary(), make().summary()
        self.assertEqual(first["xy_prefix_sha256"], second["xy_prefix_sha256"])
        self.assertEqual(first["consumed_microbatches"], 2)
        self.assertEqual(first["prefetched_unconsumed_microbatches"], 1)
        self.assertEqual(first["source_examples"], {"gsm8k": 1, "mbpp": 1})
        self.assertEqual(first["supervised_targets"], 2)
        broken = PrefixAudit(85, 1, 2)
        broken.enqueue([("gsm8k", "gsm8k:7", 2, 2)])
        with self.assertRaises(ValueError):
            broken.consume(torch.tensor([[1, 2]]), torch.tensor([[-1, 2]]))

    def test_applied_lr_is_captured_before_update_separately_from_boundary(self):
        audit = PrefixAudit(85, 1, 1)
        audit.initial_lrs = [0.02, 0.008]
        audit.enqueue([("gsm8k", "gsm8k:1", 2, 1)])
        audit.consume(torch.tensor([[1, 2]], dtype=torch.int32),
                      torch.tensor([[-1, 2]], dtype=torch.int64))
        applied, boundary = 0.8220588235294117, 0.8235294117647058
        groups = [{"lr": 0.02 * applied}, {"lr": 0.008 * applied}]
        audit.record_applied_lr(1, applied, 0.85, groups, boundary)
        audit.finish_step(1)  # called only after optimizer.step() completes
        record = audit.summary()["steps"][0]
        self.assertEqual(record["applied_group_lrs"], [g["lr"] for g in groups])
        self.assertNotEqual(record["applied_lr_multiplier"],
                            record["theoretical_boundary_lr_multiplier"])
        self.assertEqual(audit.summary()["last_applied_lr_multiplier"], applied)

    def test_paired_prefix_and_lr_comparison(self):
        with TemporaryDirectory() as tmp:
            c, t = Path(tmp) / "c.json", Path(tmp) / "t.json"
            c.write_text(json.dumps(audit_fixture(50)))
            t.write_text(json.dumps(audit_fixture(85)))
            result = compare_audits(c, t)
            self.assertEqual(result["matched_xy_prefix_sha256"], "identical")
            self.assertEqual(result["control_applied_lr_multipliers"][-1], 0.0)
            self.assertGreater(result["treatment_applied_lr_multipliers"][-1], 0.8)
            self.assertNotEqual(result["treatment_applied_lr_multipliers"][-1],
                                result["treatment_boundary_multiplier"])
            wrong_lr = audit_fixture(85)
            wrong_lr["steps"][-1]["applied_group_lrs"] = [0.0]
            t.write_text(json.dumps(wrong_lr))
            with self.assertRaises(ValueError):
                compare_audits(c, t)
            t.write_text(json.dumps(audit_fixture(85, xy="changed")))
            with self.assertRaises(ValueError):
                compare_audits(c, t)

    def test_full_configuration_and_parent_guard(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            audits = []
            parents = []
            for condition, horizon in (("control", 50), ("treatment", 85)):
                tag = ("d12_exp81_control_sft50" if condition == "control" else
                       "d12_exp81_schedule85_stop50_sft")
                directory = root / "chatsft_checkpoints" / tag
                directory.mkdir(parents=True)
                config = {"num_iterations": horizon, "stop_after_iterations": 50,
                          "output_tag": tag, "prefix_audit_output": condition,
                          "mixture": "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1"}
                meta = {"model_config": {"n_layer": 12}, "user_config": config,
                        "compute_ledger": {"stages": [{"uid": "base", "parent": None},
                            {"parent": "base:d12_exp48_code_heavy_long_base:5040"}]}}
                (directory / "meta_000050.json").write_text(json.dumps(meta))
                audit_path = root / f"{condition}.json"
                audit_path.write_text(json.dumps(audit_fixture(horizon)))
                audits.append(audit_path)
                parent_path = root / f"{condition}-parent.json"
                parent_path.write_text(json.dumps({"base_model_sha256": "same", "optimizer_sha256": "same"}))
                parents.append(parent_path)
            self.assertEqual(compare_conditions(root, *audits, *parents)["matched_xy_prefix_sha256"], "identical")
            parents[1].write_text(json.dumps({"base_model_sha256": "same", "optimizer_sha256": "changed"}))
            with self.assertRaises(ValueError):
                compare_conditions(root, *audits, *parents)

    def test_rl_stage_uses_final_checkpoint_after_intermediate_saves(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tag = "d12_exp81_control_math_rl_30m"
            folder = root / "chatrl_checkpoints" / tag
            folder.mkdir(parents=True)
            for step in (100, 200):
                (folder / f"model_{step:06d}.pt").write_bytes(b"fixture")
            stages = [{"stage": "base_train", "model_tag": "d12_exp48_code_heavy_long_base",
                       "step": 5040, "flops": 10.0},
                      {"stage": "sft", "model_tag": "d12_exp81_control_sft50",
                       "step": 50, "flops": 2.0},
                      {"stage": "rl", "model_tag": tag, "step": 200, "flops": 3.0,
                       "parent": "sft:d12_exp81_control_sft50:50",
                       "math_tokens": 30_000_001, "code_tokens": 0,
                       "rollout_flops": 1.25}]
            (folder / "meta_000200.json").write_text(json.dumps({
                "compute_ledger": {"stages": stages, "train_flops": 15.0}}))
            official = {"budget": {"total_flops": 15.0},
                        "summary": {"final_score": 23.0, "subsets": {}}}
            with patch("scripts.exp81_control.official_result", return_value=official):
                checked = stage_check(root, "control", "rl")
            self.assertEqual(checked["step"], 200)
            self.assertEqual(checked["rl_realized"]["math_tokens"], 30_000_001)
            self.assertEqual(checked["rl_realized"]["optimizer_updates"], 200)
            self.assertEqual(checked["rl_realized"]["policy_gradient_flops"], 1.75)

    def test_parent_provenance_requires_optimizer_and_unchanged_manifests(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base_checkpoints" / "d12_exp48_code_heavy_long_base"
            base.mkdir(parents=True)
            for name in ("model_005040.pt", "optim_005040_rank0.pt"):
                (base / name).write_bytes(b"fixture")
            tokenizer = root / "tokenizer" / "tokenizer.pkl"
            tokenizer.parent.mkdir(parents=True)
            tokenizer.write_bytes(b"fixed-tokenizer")
            pretrain = {source: f"{source}-fingerprint" for source in ("finemath", "codeparrot")}
            sft = {source: f"{source}-fingerprint" for source in ("gsm8k", "mbpp", "tinygsm", "smoltalk")}
            base_meta = {"step": 5040, "model_config": {"n_layer": 12, "n_embd": 768,
                "n_head": 6, "sequence_len": 1024, "window_pattern": "L"},
                "compute_ledger": {"train_flops": 10.0, "stages": [{"stage": "base_train",
                    "model_tag": "d12_exp48_code_heavy_long_base", "step": 5040,
                    "data": {"pretrain": pretrain}}]}}
            (base / "meta_005040.json").write_text(json.dumps(base_meta))
            original = root / "chatsft_checkpoints" / "d12_exp48_code_heavy_long_sft"
            original.mkdir(parents=True)
            (original / "meta_000085.json").write_text(json.dumps({"compute_ledger": {
                "stages": [{"parent": "base:d12_exp48_code_heavy_long_base:5040",
                            "mixture": "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1",
                            "data": {"sft": sft}}]}}))
            for kind, mapping in (("pretrain", pretrain), ("sft", sft), ("rl", {"gsm8k": "rl-gsm8k"})):
                for source, fingerprint in mapping.items():
                    folder = root / "data" / (source if kind == "pretrain" else f"{kind}/{source}")
                    folder.mkdir(parents=True)
                    manifest = {"fingerprint": fingerprint, "outputs": []}
                    if kind != "pretrain":
                        payload = f"{kind}:{source}\n".encode()
                        (folder / "train.jsonl").write_bytes(payload)
                        manifest["outputs"] = [{"file": "train.jsonl",
                                                "content_sha256": hashlib.sha256(payload).hexdigest()}]
                    (folder / "manifest.json").write_text(json.dumps(manifest))
            census_hash = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
            original_read = __import__("scripts.exp81_control", fromlist=["read_json"]).read_json
            def fixture_read(path):
                if str(path) == "results/exp34_sft_token_census.json":
                    return {"tokenizer_sha256": census_hash}
                return original_read(path)
            with patch("scripts.exp81_control.projected_costs", return_value={"base": 10.0}), \
                 patch("scripts.exp81_control.read_json", side_effect=fixture_read):
                record = parent_provenance(root)
                self.assertEqual(record["grad_accum_steps"], 16)
                (base / "optim_005040_rank0.pt").unlink()
                with self.assertRaises(FileNotFoundError):
                    parent_provenance(root)
                (base / "optim_005040_rank0.pt").write_bytes(b"fixture")
                changed = root / "data" / "sft" / "gsm8k" / "manifest.json"
                changed.write_text(json.dumps({"fingerprint": "wrong", "outputs": []}))
                with self.assertRaises(ValueError):
                    parent_provenance(root)

    def test_slurm_spool_copy_resolves_repository(self):
        with TemporaryDirectory() as tmp:
            copied = Path(tmp) / "exp81_sft_lr_schedule.sh"
            shutil.copyfile(ROOT / "runs" / copied.name, copied)
            process = subprocess.run(["bash", str(copied)], cwd=tmp,
                env={**os.environ, "SLURM_SUBMIT_DIR": str(ROOT), "EXP81_PATH_CHECK_ONLY": "1"},
                capture_output=True, text=True, check=True)
            self.assertIn(f"Resolved Exp81 repository: {ROOT}", process.stdout)

    def test_spooled_startup_checks_required_files_and_overwrite(self):
        with TemporaryDirectory() as tmp:
            temporary = Path(tmp)
            repository = temporary / "repository"
            repository.mkdir()
            copied = temporary / "spool" / "slurm_script"
            copied.parent.mkdir()
            shutil.copyfile(ROOT / "runs" / "exp81_sft_lr_schedule.sh", copied)
            for relative in ("README.md", "scripts/exp81_control.py",
                             "results/exp34_sft_token_census.json",
                             "results/d12_exp48_code_heavy_long_sft.json",
                             "results/d12_exp69_sft50_sft.json",
                             "results/d12_exp69_sft50_math_rl_30m.json",
                             "data/val/math_val.jsonl", "data/val/code_val.jsonl"):
                path = repository / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture")
            home = temporary / "home"
            activation = home / "projects" / "CS433-project2-LLM" / ".venv" / "bin" / "activate"
            activation.parent.mkdir(parents=True)
            activation.write_text("# isolated startup fixture\n")
            base = temporary / "nanochat"
            files = [base / "tokenizer" / name for name in ("tokenizer.pkl", "token_bytes.pt")]
            files += [base / "base_checkpoints" / "d12_exp48_code_heavy_long_base" / name
                      for name in ("model_005040.pt", "meta_005040.json", "optim_005040_rank0.pt")]
            files += [base / "chatsft_checkpoints" / "d12_exp48_code_heavy_long_sft" / "meta_000085.json"]
            files += [base / "data" / source / "manifest.json" for source in ("finemath", "codeparrot")]
            files += [base / "data" / "sft" / source / name
                      for source in ("gsm8k", "mbpp", "tinygsm", "smoltalk")
                      for name in ("manifest.json", "train.jsonl")]
            files += [base / "data" / "rl" / "gsm8k" / name
                      for name in ("manifest.json", "train.jsonl")]
            for path in files:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture")
            env = {**os.environ, "HOME": str(home), "SLURM_SUBMIT_DIR": str(repository),
                   "EXP81_STARTUP_CHECK_ONLY": "1", "EXP81_TEST_BASE_DIR": str(base)}
            def invoke():
                return subprocess.run(["bash", str(copied)], cwd=repository, env=env,
                                      capture_output=True, text=True)
            self.assertIn("guards passed", invoke().stdout)
            files[-1].unlink()
            failed = invoke()
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("Missing required file", failed.stderr)
            files[-1].write_text("fixture")
            for tag in (tag for pair in TAGS.values() for tag in pair):
                result = repository / "results" / f"{tag}.json"
                result.write_text("existing result")
                failed = invoke()
                self.assertNotEqual(failed.returncode, 0)
                self.assertIn("Result already exists", failed.stderr)
                result.unlink()
            sft_checkpoint = base / "chatsft_checkpoints" / TAGS["control"][0]
            sft_checkpoint.mkdir(parents=True)
            failed = invoke()
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("Checkpoint already exists", failed.stderr)
            sft_checkpoint.rmdir()
            (base / "chatrl_checkpoints" / "d12_exp81_control_math_rl_30m").mkdir(parents=True)
            failed = invoke()
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("Checkpoint already exists", failed.stderr)

    def test_rl_command_and_output_tags_are_shared_and_unique(self):
        runner = (ROOT / "runs" / "exp81_sft_lr_schedule.sh").read_text()
        self.assertEqual(runner.count("python -u -m scripts.chat_rl"), 1)
        for flag in ("--source=sft", "--model-step=50", "--math-tokens=30000000",
                     "--code-tokens=0", "--run=dummy"):
            self.assertIn(flag, runner)
        tags = [tag for pair in TAGS.values() for tag in pair]
        self.assertEqual(len(tags), len(set(tags)))
        self.assertNotIn(BASE_TAG, tags)
        self.assertTrue(all("exp81" in tag for tag in tags))
        self.assertEqual(set(tags), {
            "d12_exp81_control_sft50", "d12_exp81_control_math_rl_30m",
            "d12_exp81_schedule85_stop50_sft", "d12_exp81_schedule85_stop50_math_rl_30m",
        })


if __name__ == "__main__":
    unittest.main()
