"""One-step end-to-end CPU smoke test using already prepared catalog smoke data.

Run from the repository root, e.g.:
    python -m tests.smoke_moe exp13
    python -m tests.smoke_moe exp14

All new checkpoints and submission files live in a disposable temporary directory.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


VARIANTS = {
    "exp13": (8, 1, 4, "runs/exp13_moe8_top1_reproduce.sh"),
    "exp14": (4, 2, 2, "runs/exp14_moe4_top2_reproduce.sh"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--source-base", type=Path, default=Path.home() / ".cache/nanochat_smoke")
    args = parser.parse_args()
    experts, top_k, hidden, runner = VARIANTS[args.variant]
    source = args.source_base.expanduser().resolve()
    for path in (source / "tokenizer", source / "data/finemath", source / "data/codeparrot",
                 source / "data/sft/gsm8k", source / "data/sft/mbpp"):
        if not path.exists():
            parser.error(f"Prepared catalog smoke source is missing: {path}")

    with tempfile.TemporaryDirectory(prefix=f"{args.variant}_moe_") as directory:
        base = Path(directory)
        (base / "data").symlink_to(source / "data", target_is_directory=True)
        (base / "tokenizer").symlink_to(source / "tokenizer", target_is_directory=True)
        env = {**os.environ, "NANOCHAT_BASE_DIR": str(base), "OMP_NUM_THREADS": "1"}
        tag = f"{args.variant}_isolated_smoke"
        architecture = [f"--moe-experts={experts}", f"--moe-top-k={top_k}",
                        f"--moe-expert-hidden-multiplier={hidden}"]
        stages = [
            ("pretraining", [sys.executable, "-m", "scripts.base_train", "--device-type=cpu",
                              "--depth=2", "--aspect-ratio=64", "--head-dim=64", "--max-seq-len=64",
                              "--window-pattern=L", *architecture,
                              "--mixture=finemath:0.8,codeparrot:0.2", "--device-batch-size=1", "--batch-size=1",
                              "--num-iterations=1", "--eval-every=-1", "--sample-every=-1", f"--model-tag={tag}", "--run=dummy"]),
            ("SFT", [sys.executable, "-m", "scripts.chat_sft", "--device-type=cpu",
                     f"--model-tag={tag}", f"--output-tag={tag}", "--mixture=gsm8k:0.2,mbpp:1",
                     "--max-seq-len=64", "--device-batch-size=1", "--batch-size=2",
                     "--num-iterations=1", "--eval-every=-1", "--val-every=-1", "--run=dummy"]),
            ("evaluation", [sys.executable, "-m", "scripts.evaluate", "--model", f"sft:{tag}",
                            "--families", "math", "--max-problems", "1", "--batch-size", "1"]),
            ("packaging", [sys.executable, "-m", "scripts.make_submission", "--model", f"sft:{tag}",
                           "--runner", runner, "--out", str(base / "submission")]),
            ("submission evaluation", [sys.executable, "-m", "scripts.evaluate", "--submission", str(base / "submission"),
                                       "--families", "math", "--max-problems", "1", "--batch-size", "1"]),
        ]
        print(f"{args.variant}: temporary base {base}", flush=True)
        for name, command in stages:
            print(f"{args.variant}: {name} starting", flush=True)
            result = subprocess.run(command, env=env, capture_output=True, text=True)
            print(f"{args.variant}: {name} exit={result.returncode}", flush=True)
            output = result.stdout + result.stderr
            for line in output.splitlines():
                if any(key in line for key in ("step 000", "expert utilization layer", "Training FLOPs of this run:",
                                                "FINAL SCORE:", "C_total:", "status:", "Data: ", "WARNING runner:")):
                    print(line, flush=True)
            if result.returncode:
                print(output[-6000:], flush=True)
                raise SystemExit(result.returncode)
        with open(base / "chatsft_checkpoints" / tag / "meta_000001.json", encoding="utf-8") as file:
            metadata = json.load(file)
        config = metadata["model_config"]
        assert (config["moe_experts"], config["moe_top_k"], config["moe_expert_hidden_multiplier"]) == (experts, top_k, hidden)
        assert any(stage["stage"] == "sft" and stage["flops"] > 0
                   for stage in metadata["compute_ledger"]["stages"])
        print(f"{args.variant}: SMOKE OK", flush=True)


if __name__ == "__main__":
    main()
