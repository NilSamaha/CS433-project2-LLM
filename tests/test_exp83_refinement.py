import copy
import unittest

from scripts.exp83_feasibility import SLOTS, make_targets


class Exp83TargetTests(unittest.TestCase):
    def setUp(self):
        self.audit = {"optimizer_updates": 50, "consumed_microbatches": 800,
                      "target_slots": SLOTS, "supervised_targets": 19_472_221,
                      "source_supervised_tokens": {"gsm8k": 1_758_626, "mbpp": 211_050,
                                                   "tinygsm": 2_154_042, "smoltalk": 15_348_503}}

    def test_prespecified_reallocation_preserves_gsm_share(self):
        plans = make_targets(self.audit)
        control, treatment = plans["Exp83Control"], plans["Exp83Treatment"]
        self.assertEqual(treatment["gsm8k"], control["gsm8k"])
        self.assertAlmostEqual(treatment["mbpp"], 2 * control["mbpp"])
        self.assertAlmostEqual(treatment["tinygsm"], 1.25 * control["tinygsm"])
        self.assertAlmostEqual(sum(treatment.values()), 1)
        self.assertLess(treatment["smoltalk"], control["smoltalk"])

    def test_rejects_unmatched_consumption(self):
        bad = copy.deepcopy(self.audit)
        bad["consumed_microbatches"] = 799
        with self.assertRaises(ValueError):
            make_targets(bad)
        bad = copy.deepcopy(self.audit)
        bad["source_supervised_tokens"]["mbpp"] -= 1
        with self.assertRaises(ValueError):
            make_targets(bad)


if __name__ == "__main__":
    unittest.main()
