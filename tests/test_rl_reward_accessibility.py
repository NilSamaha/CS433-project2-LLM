"""Synthetic tests for the fixed, inference-only reward panel."""

import unittest
from unittest.mock import patch

from scripts.rl_reward_accessibility import choose_panel, compare_reports, reward_statistics


class RewardAccessibilityTests(unittest.TestCase):
    def test_deterministic_domain_panel_and_unique_ids(self):
        tasks = {source: list(range(40)) for source in ("gsm8k", "tinygsm", "mbpp")}
        def fake_problem(source, index, _conversation):
            return None if index == 0 else {"id": f"{source}/{index}"}
        with patch("scripts.rl_reward_accessibility.rl.make_problem", side_effect=fake_problem):
            first = choose_panel(tasks, per_domain=32, seed=8)
            second = choose_panel(tasks, per_domain=32, seed=8)
            other = choose_panel(tasks, per_domain=32, seed=9)
        self.assertEqual(first, second)
        self.assertNotEqual(first, other)
        self.assertEqual([sum(p["source"] == source for p in first)
                          for source in ("gsm8k", "tinygsm", "mbpp")], [32, 16, 16])
        self.assertEqual(len({p["id"] for p in first}), 64)
        with self.assertRaises(ValueError):
            choose_panel(tasks, per_domain=31)

    def test_group_statistics_and_source_separation(self):
        rows = [
            {"source": "gsm8k", "rewards": [0.0] * 16,
             "generated_tokens_total": 160, "extracted_count": 0, "valid_code_count": 0},
            {"source": "gsm8k", "rewards": [1.0] * 8 + [0.0] * 8,
             "generated_tokens_total": 128, "extracted_count": 12, "valid_code_count": 0},
            {"source": "mbpp", "rewards": [1.0] * 16,
             "generated_tokens_total": 64, "extracted_count": 16, "valid_code_count": 16},
        ]
        stats = reward_statistics(rows)
        self.assertEqual(stats["gsm8k"]["mean_reward"], 0.25)
        self.assertEqual(stats["gsm8k"]["all_incorrect"], 0.5)
        self.assertEqual(stats["gsm8k"]["mixed"], 0.5)
        self.assertEqual(stats["gsm8k"]["mean_within_group_variance"], 0.125)
        self.assertEqual(stats["mbpp"]["all_correct"], 1.0)
        self.assertEqual(stats["mbpp"]["valid_code_rate"], 1.0)
        self.assertIsNone(stats["gsm8k"]["valid_code_rate"])

    def test_paired_comparison_requires_identical_panel(self):
        row = {"source": "mbpp", "id": "mbpp/4", "rewards": [0.0] * 16}
        before = {"model": "sft:a:25", "panel_sha256": "same", "sampling": {"num_samples": 16},
                  "per_problem": [row]}
        after = {**before, "model": "sft:b:50",
                 "per_problem": [{**row, "rewards": [1.0] + [0.0] * 15}]}
        paired = compare_reports(before, after)["paired"]
        self.assertEqual(paired[0]["before_mean_reward"], 0.0)
        self.assertTrue(paired[0]["after_mixed"])
        with self.assertRaises(ValueError):
            compare_reports(before, {**after, "panel_sha256": "different"})
        with self.assertRaises(ValueError):
            compare_reports(before, {**after, "per_problem": []})


if __name__ == "__main__":
    unittest.main()
