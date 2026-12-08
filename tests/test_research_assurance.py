"""Synthetic distinct-stage and manifest-integrity checks."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.research_assurance import checkpoint_metadata, distinct_stages, inspect_manifests


class ResearchAssuranceTests(unittest.TestCase):
    def test_shared_stages_count_once_and_ledger_sums(self):
        parent = {"uid": "base", "stage": "base_train", "flops": 10.0, "step": 3,
                  "model_tag": "base", "data": {}}
        first = {"uid": "first", "stage": "sft", "flops": 2.0, "step": 4,
                 "model_tag": "a", "data": {}}
        second = {"uid": "second", "stage": "sft", "flops": 3.0, "step": 5,
                  "model_tag": "b", "data": {}}
        metas = [{"compute_ledger": {"stages": [parent, first], "train_flops": 12.0}},
                 {"compute_ledger": {"stages": [parent, second], "train_flops": 13.0}}]
        inventory = distinct_stages(metas)
        self.assertEqual(inventory["distinct_saved_stage_flops"], 15.0)
        self.assertEqual(inventory["distinct_stage_count"], 3)
        earlier = {**first, "uid": "early", "step": 2, "flops": 1.0}
        with_snapshot = distinct_stages(metas + [{"compute_ledger": {"stages": [parent, earlier]}}])
        self.assertEqual(with_snapshot["distinct_saved_stage_flops"], 15.0)
        self.assertEqual(with_snapshot["superseded_stage_snapshots"], 1)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "chatsft_checkpoints" / "a"
            folder.mkdir(parents=True)
            (folder / "model_000004.pt").write_bytes(b"fixture")
            (folder / "meta_000004.json").write_text(json.dumps({**metas[0], "step": 4}))
            self.assertEqual(checkpoint_metadata(root, "sft:a:4"), {**metas[0], "step": 4})
            with self.assertRaises(FileNotFoundError):
                checkpoint_metadata(root, "sft:a:5")

    def test_manifest_matches_ledger_fingerprint(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "data" / "rl" / "gsm8k"
            folder.mkdir(parents=True)
            output = folder / "train.jsonl"
            output.write_text('{"messages": []}\n')
            content = hashlib.sha256(output.read_bytes()).hexdigest()
            document = {"spec": {"registry": "gsm8k"}, "pipeline_version": "1.1",
                        "outputs": [{"file": "train.jsonl", "content_sha256": content}],
                        "counts": {"train": 1}, "decontamination": {"removed": 0}}
            document["fingerprint"] = hashlib.sha256(json.dumps({
                "spec": document["spec"], "version": document["pipeline_version"],
                "outputs": [("train.jsonl", content)]}, sort_keys=True).encode()).hexdigest()
            (folder / "manifest.json").write_text(json.dumps(document))
            stage = {"data": {"rl": {"gsm8k": document["fingerprint"]}}}
            report = inspect_manifests(root, [stage], verify_content=True)
            self.assertTrue(report["rl/gsm8k"]["content_verified"])
            output.write_text("changed")
            with self.assertRaises(ValueError):
                inspect_manifests(root, [stage], verify_content=True)


if __name__ == "__main__":
    unittest.main()
