"""Isolated CPU smoke run. Uses only temporary synthetic fixtures, never project data."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from nanochat.tokenizer import RustBPETokenizer


def main():
    with tempfile.TemporaryDirectory(prefix="cs433-curriculum-") as directory:
        root = Path(directory)
        tokenizer = RustBPETokenizer.train_from_iterator(
            ("math code answer python number addition loop " * 20 for _ in range(60)), 300)
        tokenizer.save(root / "tokenizer")
        token_bytes = torch.tensor([len(tokenizer.decode_single_token_bytes(i)) for i in range(tokenizer.get_vocab_size())])
        torch.save(token_bytes, root / "tokenizer" / "token_bytes.pt")
        for name in ("finemath", "codeparrot"):
            source = root / "data" / name
            (source / "train").mkdir(parents=True)
            (source / "val").mkdir()
            texts = [f"{name} math code answer number {i} addition loop" for i in range(100)]
            for split in ("train", "val"):
                pq.write_table(pa.table({"text": texts}), source / split / "part.parquet", row_group_size=10)
            (source / "manifest.json").write_text(json.dumps({"fingerprint": f"smoke-{name}"}))
        answers = {
            "gsm8k": "Reasoning: 2 + 3 = 5. #### 5",
            "mbpp": "```python\ndef solution():\n    return 5\n```",
            "tinygsm": "```python\ndef solution():\n    return 2 + 3\n```",
            "smoltalk": "The answer is five.",
        }
        for name, answer in answers.items():
            source = root / "data" / "sft" / name
            source.mkdir(parents=True)
            for split in ("train", "val"):
                count = 4 if split == "train" else 3
                with (source / f"{split}.jsonl").open("w") as stream:
                    for i in range(count):
                        varied_answer = answer
                        if name == "gsm8k":
                            varied_answer = ("Reasoning: 2 + 3 = 5.\n" * (i % 6 + 1)) + "#### 5"
                        elif name in ("mbpp", "tinygsm"):
                            varied_answer = "```python\ndef solution():\n    value = 0\n" + ("    value += 1\n" * (i % 6 + 1)) + "    return value\n```"
                        row = {"messages": [{"role": "user", "content": f"Question {i}?"},
                                            {"role": "assistant", "content": varied_answer}]}
                        stream.write(json.dumps(row) + "\n")
            (source / "manifest.json").write_text(json.dumps({"fingerprint": f"smoke-{name}"}))
        schedule = root / "schedule.json"
        schedule.write_text(json.dumps({"stages": [
            {"steps": 1, "sources": {"finemath": .5, "codeparrot": .5}},
            {"steps": 2, "sources": {"finemath": .3, "codeparrot": .7}},
            {"steps": 1, "sources": {"finemath": .1, "codeparrot": .9}},
        ]}))
        env = dict(os.environ, NANOCHAT_BASE_DIR=str(root), OMP_NUM_THREADS="1")
        pretrain = [sys.executable, "-m", "scripts.base_train", "--device-type=cpu", "--depth=2",
                    "--aspect-ratio=64", "--head-dim=64", "--max-seq-len=64",
                    "--batch-size=2", "--device-batch-size=1", "--num-iterations=4",
                    "--mixture=finemath:0.3,codeparrot:0.7", f"--mixture-schedule={schedule}",
                    "--mixture-max-deviation=0.5",
                    "--eval-every=-1", "--sample-every=-1", "--model-tag=smoke_curriculum"]
        subprocess.run(pretrain, env=env, check=True)
        meta = json.loads((root / "base_checkpoints" / "smoke_curriculum" / "meta_000004.json").read_text())
        counts = meta["curriculum"]["packed_tokens_by_stage"]
        assert [sum(stage.values()) for stage in counts] == [128, 256, 128]
        default_pretrain = [arg for arg in pretrain if not arg.startswith(("--mixture-schedule=", "--mixture-max-deviation="))]
        default_pretrain[-1] = "--model-tag=smoke_default"
        subprocess.run(default_pretrain, env=env, check=True)
        default_meta = json.loads((root / "base_checkpoints" / "smoke_default" / "meta_000004.json").read_text())
        assert "curriculum" not in default_meta
        assert "packed_tokens_by_stage" not in default_meta["dataloader_state_dict"]
        for order in ("easy", "hard", "random"):
            sft = [sys.executable, "-m", "scripts.chat_sft", "--device-type=cpu", "--source=base",
                   "--model-tag=smoke_curriculum", "--model-step=4", f"--output-tag=smoke_sft_{order}",
                   "--mixture=gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1", "--batch-size=4",
                   "--device-batch-size=2", "--num-iterations=85", "--eval-every=-1",
                   "--eval-tokens=128", "--val-every=-1", f"--curriculum-order={order}"]
            subprocess.run(sft, env=env, check=True)
        metas = []
        for order in ("easy", "hard", "random"):
            meta_paths = list((root / "chatsft_checkpoints" / f"smoke_sft_{order}").glob("meta_*.json"))
            assert len(meta_paths) == 1
            metas.append(json.loads(meta_paths[0].read_text()))
        actual_steps = {meta["step"] for meta in metas}
        assert len(actual_steps) == 1 and 0 < next(iter(actual_steps)) < 85
        assert all(meta["curriculum"]["requested_steps"] == 85 for meta in metas)
        assert all(meta["curriculum"]["actual_steps"] == meta["step"] for meta in metas)
        assert all(meta["user_config"]["num_iterations"] == meta["step"] for meta in metas)
        assert all(meta["curriculum"]["examples"] <= meta["curriculum"]["mixture_rows"] for meta in metas)
        assert all(meta["curriculum"]["discarded_microbatches"] == 1 for meta in metas)
        hashes = {meta["curriculum"]["inventory_sha256"] for meta in metas}
        assert len(hashes) == 1, hashes
        assert len({meta["curriculum"]["sample_multiplicities_sha256"] for meta in metas}) == 1
        assert len({meta["curriculum"]["order_sha256"] for meta in metas}) == 3
        assert len({meta["compute_ledger"]["train_flops"] for meta in metas}) == 1
        assert all(len(meta["compute_ledger"]["stages"]) == 2 for meta in metas)
        assert all("family_token_shares" in quarter for meta in metas for quarter in meta["curriculum"]["quarters"])
        default_sft = [arg for arg in sft if not arg.startswith(("--curriculum-order=", "--curriculum-seed="))]
        default_sft[default_sft.index("--output-tag=smoke_sft_random")] = "--output-tag=smoke_sft_default"
        subprocess.run(default_sft, env=env, check=True)
        default_meta_paths = list((root / "chatsft_checkpoints" / "smoke_sft_default").glob("meta_*.json"))
        assert len(default_meta_paths) == 1
        default_sft_meta = json.loads(default_meta_paths[0].read_text())
        assert "curriculum" not in default_sft_meta
        print(f"SMOKE OK: staged/default pretraining, {next(iter(actual_steps))} one-pass SFT steps, "
              f"matching inventories across three orders and cumulative FLOPs; default SFT {default_sft_meta['step']} steps")


if __name__ == "__main__":
    main()
