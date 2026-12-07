import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from nanochat.curriculum import MixtureStage, load_mixture_schedule
from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.sft_curriculum import (complete_optimizer_steps, build_order, minibatch_orders,
                                     inventory_hash, difficulty)


class TinyTokenizer:
    def get_bos_token_id(self):
        return 1

    def encode(self, documents, prepend, num_threads):
        return [[prepend] + [int(document)] * 3 for document in documents]


class UnequalLengthTokenizer(TinyTokenizer):
    def encode(self, documents, prepend, num_threads):
        return [[prepend] + [int(document)] * (4 if int(document) == 11 else 9) for document in documents]


def fake_source_batches(name, split, resume_state, tokenizer_batch_size):
    token = 11 if name == "finemath" else 22
    epoch = 1
    while True:
        yield [str(token)] * 2, {"pq_idx": 0, "rg_idx": epoch, "epoch": epoch}
        epoch += 1


class CurriculumTests(unittest.TestCase):
    def test_schedule_validation_and_packed_source_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            path.write_text(json.dumps({"stages": [
                {"steps": 10, "sources": {"finemath": .5, "codeparrot": .5}},
                {"steps": 20, "sources": {"finemath": .3, "codeparrot": .7}},
                {"steps": 10, "sources": {"finemath": .1, "codeparrot": .9}},
            ]}))
            parse = lambda sources: list(sources.items())
            stages = load_mixture_schedule(path, 40, parse)
            with self.assertRaises(ValueError):
                load_mixture_schedule(path, 39, parse)
            with patch("nanochat.dataloader._source_batches", fake_source_batches):
                loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
                    TinyTokenizer(), 4, 16, "train", list(stages[0].mixture),
                    device="cpu", buffer_size=4, curriculum_stages=stages)
                states = []
                for _ in range(40):
                    x, y, state = next(loader)
                    self.assertEqual(tuple(x.shape), (4, 16))
                    self.assertEqual(tuple(y.shape), (4, 16))
                    states.append(state)
            counts = states[-1]["packed_tokens_by_stage"]
            self.assertEqual([sum(stage.values()) for stage in counts], [640, 1280, 640])
            math = sum(stage["finemath"] for stage in counts)
            self.assertLess(abs(math / 2560 - .3), .02)
            self.assertEqual(states[-1]["emitted_batches"], 40)
            self.assertGreater(states[-1]["sources"]["finemath"]["epoch"], 1)

    def test_default_loader_has_no_curriculum_state(self):
        with patch("nanochat.dataloader._source_batches", fake_source_batches):
            loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
                TinyTokenizer(), 2, 8, "train", [("finemath", .3), ("codeparrot", .7)],
                device="cpu", buffer_size=4)
            _x, _y, state = next(loader)
        self.assertNotIn("packed_tokens_by_stage", state)
        self.assertNotIn("packed_tokens", state)

    def test_optional_source_accounting_preserves_default_packing(self):
        mixture = [("finemath", .3), ("codeparrot", .7)]
        with patch("nanochat.dataloader._source_batches", fake_source_batches):
            plain = tokenizing_distributed_data_loader_with_state_bos_bestfit(
                UnequalLengthTokenizer(), 2, 8, "train", mixture,
                device="cpu", buffer_size=4)
            tracked = tokenizing_distributed_data_loader_with_state_bos_bestfit(
                UnequalLengthTokenizer(), 2, 8, "train", mixture,
                device="cpu", buffer_size=4, track_source_packing=True)
            for step in range(5):
                plain_x, plain_y, plain_state = next(plain)
                tracked_x, tracked_y, tracked_state = next(tracked)
                self.assertTrue(torch.equal(plain_x, tracked_x))
                self.assertTrue(torch.equal(plain_y, tracked_y))
                self.assertEqual(plain_state["tokens"], tracked_state["tokens"])
                self.assertEqual(sum(tracked_state["packed_tokens"].values()), (step + 1) * 2 * 8)
            self.assertGreater(sum(tracked_state["tokens"].values()),
                               sum(tracked_state["packed_tokens"].values()))

    def test_packed_feedback_handles_unequal_document_lengths(self):
        stages = [MixtureStage(100, (("finemath", .5), ("codeparrot", .5))),
                  MixtureStage(200, (("finemath", .3), ("codeparrot", .7))),
                  MixtureStage(100, (("finemath", .1), ("codeparrot", .9)))]
        with patch("nanochat.dataloader._source_batches", fake_source_batches):
            loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
                UnequalLengthTokenizer(), 4, 32, "train", list(stages[0].mixture),
                device="cpu", buffer_size=20, curriculum_stages=stages)
            for _ in range(400):
                _x, _y, state = next(loader)
        counts = state["packed_tokens_by_stage"]
        self.assertEqual([sum(stage.values()) for stage in counts], [12800, 25600, 12800])
        self.assertLess(abs(sum(stage["finemath"] for stage in counts) / 51200 - .3), .02)

    def test_sft_inventory_and_reverse_order(self):
        features = [[("gsm8k", float(i % 20), 5, i)] if i % 2 else
                    [("mbpp", float(i % 20), 5, i)] for i in range(160)]
        rows_a, scores_a, families_a = build_order(features, 8, 42)
        rows_b, scores_b, families_b = build_order(features, 8, 42)
        self.assertEqual((rows_a, scores_a, families_a), (rows_b, scores_b, families_b))
        orders = minibatch_orders(20, 42)
        self.assertEqual(orders["hard"], orders["easy"][::-1])
        self.assertEqual(set(orders["random"]), set(orders["easy"]))
        self.assertLess(sum(scores_a[:5]), sum(scores_a[-5:]))
        x = torch.arange(160 * 4, dtype=torch.int32).reshape(160, 4)
        y = torch.arange(160 * 4, dtype=torch.int64).reshape(160, 4)
        self.assertEqual(inventory_hash(x, y, rows_a, 8), inventory_hash(x, y, rows_b, 8))
        self.assertGreater(difficulty({"messages": [{"role": "assistant", "content": "```python\nfor i in range(5):\n  x += i\n```"}]}, "mbpp"), 0)
        self.assertEqual(difficulty({"messages": []}, "smoltalk"), 0)

    def test_sft_requested_horizon_exceeds_one_pass(self):
        self.assertEqual(complete_optimizer_steps(1344, 16, 85), (84, 0))
        self.assertEqual(complete_optimizer_steps(1345, 16, 85), (84, 1))
        self.assertEqual(complete_optimizer_steps(1359, 16, 85), (84, 15))

    def test_sft_exact_boundary_and_requested_cap(self):
        self.assertEqual(complete_optimizer_steps(1360, 16, 85), (85, 0))
        self.assertEqual(complete_optimizer_steps(1361, 16, 85), (85, 1))
        self.assertEqual(complete_optimizer_steps(16, 16, 85), (1, 0))
        self.assertEqual(complete_optimizer_steps(15, 16, 85), (0, 15))


if __name__ == "__main__":
    unittest.main()
