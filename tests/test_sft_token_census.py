import json
import tempfile
import unittest
from pathlib import Path

from scripts.sft_token_census import SOURCES, census


class FixtureTokenizer:
    """Small deterministic formatter with the official BOS/mask conventions."""

    def get_bos_token_id(self):
        return 1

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


if __name__ == "__main__":
    unittest.main()
