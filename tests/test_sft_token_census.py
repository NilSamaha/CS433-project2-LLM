import json
import tempfile
import unittest
from pathlib import Path

from scripts.sft_token_census import SOURCES, census
from scripts.sft_token_census import load_training_sources
from nanochat.sft_token_sampler import build_plan, example_metrics, render_plan_batch, rows_sha256
from scripts.exp34_sft_dry_run import EXPECTED_PACKING, make_dry_run, sha256_file, verify_census


class FixtureTokenizer:
    """Small deterministic formatter with the official BOS/mask conventions."""

    def get_bos_token_id(self):
        return 1

    def encode_special(self, token):
        return {"<|user_start|>": 2, "<|user_end|>": 3}[token]

    def render_conversation(self, conversation, max_tokens=2048):
        question, answer = conversation["messages"]
        ids = [1, 2] + [10] * len(question["content"]) + [3, 4]
        mask = [0] * len(ids)
        ids += [20] * len(answer["content"]) + [5]
        mask += [1] * (len(answer["content"]) + 1)
        return ids[:max_tokens], mask[:max_tokens]


def make_fixture(root, answers=None):
    answers = answers or {}
    for source in SOURCES:
        directory = root / "data" / "sft" / source
        directory.mkdir(parents=True)
        (directory / "manifest.json").write_text(json.dumps({"fingerprint": f"fixture-{source}",
                                                       "counts": {"train": 1}}))
        (directory / "train.jsonl").write_text(json.dumps({
            "messages": [{"role": "user", "content": "p"},
                         {"role": "assistant", "content": answers.get(source, "a")}]}) + "\n")


class CensusTests(unittest.TestCase):
    def test_prompt_and_other_non_loss_are_separate(self):
        class ToolTokenizer(FixtureTokenizer):
            def render_conversation(self, conversation, max_tokens=2048):
                ids = [1, 2, 10, 3, 4, 20, 30, 5]
                mask = [0, 0, 0, 0, 0, 1, 0, 1]
                return ids[:max_tokens], mask[:max_tokens]

        metrics = example_metrics(ToolTokenizer(), {"messages": []}, 8)
        self.assertEqual(metrics, (8, 2, 4, 2))

    def test_repeats_mask_padding_and_train_only(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_fixture(root)
            result = census(root, FixtureTokenizer(), max_seq_len=9, device_batch_size=2,
                            batch_size=4, buffer_size=2)
            self.assertEqual(result, census(root, FixtureTokenizer(), max_seq_len=9,
                                            device_batch_size=2, batch_size=4, buffer_size=2))
        self.assertEqual({s: result["nominal_mixture"][s]["entries"] for s in SOURCES},
                         {"gsm8k": 4, "mbpp": 8, "tinygsm": 1, "smoltalk": 1})
        self.assertEqual(result["packing"]["optimizer_steps"], 3)
        self.assertEqual(result["packing"]["trained_device_microbatches"], 6)
        self.assertEqual(result["packing"]["threshold_device_microbatch"], 7)
        self.assertEqual(result["packing"]["rows"], 12)
        self.assertEqual(result["packing"]["supervised_target_tokens"], 24)
        self.assertEqual(result["packing"]["non_loss_target_tokens"], 48)
        self.assertEqual(result["packing"]["padding_target_tokens"], 36)
        self.assertEqual(result["packing"]["target_slots"], 108)
        self.assertEqual({s: result["packed_trained"][s]["entries"] for s in SOURCES},
                         {"gsm8k": 3, "mbpp": 7, "tinygsm": 1, "smoltalk": 1})
        self.assertEqual(result["packing"]["prefetched_device_microbatches"], 1)
        self.assertEqual(sum(result["packed_trained"][s]["example_exposure_histogram"].get(0, 0)
                             for s in SOURCES), 0)
        self.assertAlmostEqual(sum(result["packed_shares"]["supervised_tokens"].values()), 1)
        self.assertLessEqual(result["moderate_recommendation"]["estimated_full_source_passes"]["mbpp"], 16)
        self.assertAlmostEqual(sum(result["moderate_recommendation"]["supervised_token_shares"].values()), 1)

    def test_truncation_and_supervised_tokens(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_fixture(root, {"mbpp": "a" * 20})
            result = census(root, FixtureTokenizer(), max_seq_len=9, device_batch_size=2,
                            batch_size=4, buffer_size=2)
        mbpp = result["unique_training"]["mbpp"]
        self.assertEqual(mbpp["full_rendered_tokens"], 26)
        self.assertEqual(mbpp["full_supervised_tokens"], 21)
        self.assertEqual(mbpp["truncated_rendered_tokens"], 10)
        self.assertEqual(mbpp["truncated_supervised_tokens"], 5)
        self.assertEqual(mbpp["examples_truncated"], 1)
        packing = result["packing"]
        self.assertEqual(packing["supervised_target_tokens"] + packing["non_loss_target_tokens"] +
                         packing["padding_target_tokens"], packing["target_slots"])

    def test_manifest_count_is_checked(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_fixture(root)
            path = root / "data" / "sft" / "gsm8k" / "manifest.json"
            path.write_text(json.dumps({"fingerprint": "fixture", "counts": {"train": 2}}))
            with self.assertRaisesRegex(ValueError, "row mismatch"):
                census(root, FixtureTokenizer(), max_seq_len=9, device_batch_size=2, batch_size=4)

    def test_token_sampler_reproducible_and_exact_mask_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_fixture(root)
            tasks, _ = load_training_sources(root)
            target = {"gsm8k": .30, "mbpp": .10, "tinygsm": .30, "smoltalk": .30}
            kwargs = dict(steps=3, batch_size=4, device_batch_size=2,
                          max_seq_len=9, buffer_size=2, tolerance=.12)
            plan = build_plan(tasks, FixtureTokenizer(), target, **kwargs)
            repeated = build_plan(tasks, FixtureTokenizer(), target, **kwargs)
            self.assertEqual(plan, repeated)
            self.assertEqual(plan["rows_sha256"], rows_sha256(plan["rows"]))
            self.assertEqual(len(plan["rows"]), 12)
            self.assertEqual(plan["training_target_slots"], 108)
            self.assertEqual(plan["exposure"]["mbpp"]["max_exposure"],
                             plan["exposure"]["mbpp"]["mean_passes_over_all_unique_examples"])
            supervised = 0
            for micro_index in range(6):
                x, y = render_plan_batch(plan, tasks, FixtureTokenizer(), micro_index)
                self.assertEqual(tuple(x.shape), (2, 9))
                self.assertEqual(tuple(y.shape), (2, 9))
                supervised += int((y != -1).sum())
            self.assertEqual(supervised, plan["supervised_target_tokens"])
            for task in tasks.values():
                task._file.close()

    def test_mbpp_exposure_limit_can_make_quota_infeasible(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_fixture(root)
            tasks, _ = load_training_sources(root)
            target = {"gsm8k": .05, "mbpp": .85, "tinygsm": .05, "smoltalk": .05}
            plan = build_plan(tasks, FixtureTokenizer(), target, steps=5, batch_size=4,
                              device_batch_size=2, max_seq_len=9, buffer_size=2,
                              mbpp_max_passes=1)
            for task in tasks.values():
                task._file.close()
        self.assertEqual(plan["status"], "needs_revision")
        self.assertLessEqual(plan["exposure"]["mbpp"]["max_exposure"], 1)
        self.assertEqual(plan["training_target_slots"], 180)

    def test_moderate_quota_can_fill_fixed_horizon(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_fixture(root)
            tasks, _ = load_training_sources(root)
            target = {"gsm8k": .30, "mbpp": .02, "tinygsm": .25, "smoltalk": .43}
            plan = build_plan(tasks, FixtureTokenizer(), target, steps=85,
                              batch_size=4, device_batch_size=2, max_seq_len=9,
                              buffer_size=2, mbpp_max_passes=16, tolerance=.005)
            for task in tasks.values():
                task._file.close()
        self.assertEqual(plan["status"], "feasible")
        self.assertEqual(plan["training_target_slots"], 3060)
        self.assertLessEqual(plan["exposure"]["mbpp"]["max_exposure"], 16)

    def test_three_candidate_dry_run_has_matched_slots(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_fixture(root)
            tasks, _ = load_training_sources(root)
            fake_census = {
                "moderate_recommendation": {"supervised_token_shares":
                    {"gsm8k": .30, "mbpp": .10, "tinygsm": .30, "smoltalk": .30}},
                "packed_shares": {"supervised_tokens":
                    {"gsm8k": .20, "mbpp": .05, "tinygsm": .20, "smoltalk": .55}},
            }
            result = make_dry_run(fake_census, tasks, FixtureTokenizer(), steps=3,
                                  batch_size=4, device_batch_size=2, max_seq_len=9,
                                  buffer_size=2)
            for task in tasks.values():
                task._file.close()
        self.assertEqual(set(result["candidates"]), {"Exp34A", "Exp34B", "Exp34Control"})
        self.assertEqual(result["matched_training_target_slots"], 108)
        self.assertEqual({plan["training_target_slots"] for plan in result["candidates"].values()}, {108})

    def test_census_provenance_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_fixture(root)
            token_dir = root / "tokenizer"
            token_dir.mkdir()
            (token_dir / "tokenizer.pkl").write_bytes(b"fixed-tokenizer-fixture")
            tasks, manifests = load_training_sources(root)
            census_result = {"status": "measured_training_only",
                             "packing": EXPECTED_PACKING.copy(),
                             "manifests": json.loads(json.dumps(manifests)),
                             "tokenizer_sha256": sha256_file(token_dir / "tokenizer.pkl")}
            self.assertEqual(verify_census(census_result, root, manifests),
                             census_result["tokenizer_sha256"])
            census_result["manifests"]["mbpp"]["fingerprint"] = "changed"
            with self.assertRaisesRegex(ValueError, "manifest differs"):
                verify_census(census_result, root, manifests)


if __name__ == "__main__":
    unittest.main()
