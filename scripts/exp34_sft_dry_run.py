"""CPU-only feasibility and packed-inventory builder for Exp34 A/B/Control."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from nanochat.tokenizer import get_tokenizer
from nanochat.sft_token_sampler import build_plan, example_metrics, render_plan_batch
from scripts.sft_token_census import SOURCES, load_training_sources


EXPECTED_PACKING = {
    "optimizer_steps": 85,
    "target_slots": 44564480,
    "supervised_target_tokens": 33116090,
    "non_loss_target_tokens": 10853867,
    "padding_target_tokens": 594523,
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_census(census, base_dir, manifests):
    if census.get("status") != "measured_training_only":
        raise ValueError("Need the completed training-only census JSON")
    for key, expected in EXPECTED_PACKING.items():
        if census["packing"].get(key) != expected:
            raise ValueError(f"Unexpected census {key}: {census['packing'].get(key)}")
    for source in SOURCES:
        if census["manifests"][source] != manifests[source]:
            raise ValueError(f"Prepared {source} manifest differs from the census")
    current_tokenizer_hash = sha256_file(Path(base_dir) / "tokenizer" / "tokenizer.pkl")
    if census.get("tokenizer_sha256") != current_tokenizer_hash:
        raise ValueError("Fixed tokenizer differs from the census")
    return current_tokenizer_hash


def make_dry_run(census, tasks, tokenizer, *, cache=None, steps=85,
                 batch_size=512, device_batch_size=32, max_seq_len=1024,
                 seed=42, buffer_size=100):
    targets = {
        "Exp34A": census["moderate_recommendation"]["supervised_token_shares"],
        "Exp34B": {"gsm8k": .20, "mbpp": .02, "tinygsm": .20, "smoltalk": .58},
        "Exp34Control": census["packed_shares"]["supervised_tokens"],
    }
    if cache is None:
        cache = {source: [example_metrics(tokenizer, tasks[source][i], max_seq_len + 1)
                          for i in range(len(tasks[source]))] for source in SOURCES}
    plans = {}
    for name, target in targets.items():
        plans[name] = build_plan(tasks, tokenizer, target, steps=steps,
                                 batch_size=batch_size, device_batch_size=device_batch_size,
                                 max_seq_len=max_seq_len, seed=seed,
                                 buffer_size=buffer_size, cache=cache)
        n_microbatches = steps * batch_size // device_batch_size
        for micro_index in {0, n_microbatches // 2, n_microbatches - 1}:
            x, y = render_plan_batch(plans[name], tasks, tokenizer, micro_index)
            if tuple(x.shape) != (device_batch_size, max_seq_len) or (y != -1).sum().item() == 0:
                raise ValueError(f"Invalid replayed packed microbatch for {name}: {micro_index}")
        print(f"{name}: {plans[name]['status']}; supervised shares "
              f"{plans[name]['actual_supervised_shares']}; "
              f"MBPP max exposure {plans[name]['exposure']['mbpp']['max_exposure']}", flush=True)
    slot_counts = {plan["training_target_slots"] for plan in plans.values()}
    if len(slot_counts) != 1:
        raise AssertionError("Candidates have different SFT training-slot counts")
    return {"status": "feasible" if all(p["status"] == "feasible" for p in plans.values())
            else "needs_revision", "candidates": plans,
            "matched_training_target_slots": slot_counts.pop(),
            "method": "Deterministic per-source shuffled streams; supervised-token deficit selection; best-fit within source; MBPP at most 16 full passes"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--census", default="results/exp34_sft_token_census.json")
    parser.add_argument("--output", default="results/exp34_sft_feasibility.json")
    args = parser.parse_args()
    base_dir = os.environ.get("NANOCHAT_BASE_DIR")
    if not base_dir:
        parser.error("NANOCHAT_BASE_DIR must name the existing prepared data")
    output = Path(args.output)
    if output.exists():
        parser.error(f"Refusing to overwrite existing dry run: {output}")
    census_path = Path(args.census)
    census = json.loads(census_path.read_text(encoding="utf-8"))
    tasks, manifests = load_training_sources(base_dir)
    tokenizer_hash = verify_census(census, base_dir, manifests)
    tokenizer = get_tokenizer()
    result = make_dry_run(census, tasks, tokenizer)
    result["census_sha256"] = sha256_file(census_path)
    result["tokenizer_sha256"] = tokenizer_hash
    result["manifests"] = manifests
    result["train_jsonl_sha256"] = {source: sha256_file(
        Path(base_dir) / "data" / "sft" / source / "train.jsonl") for source in SOURCES}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {output}; overall status: {result['status']}", flush=True)
    for task in tasks.values():
        if task._file is not None:
            task._file.close()


if __name__ == "__main__":
    main()
