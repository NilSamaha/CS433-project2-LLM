"""Read-only, training-split-only token census for the original Exp20 SFT stream.

Run on Jed after the prepared data and fixed tokenizer are available. This does
not load a model, change the data, or evaluate validation/test examples.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path

from nanochat.tokenizer import get_tokenizer
from nanochat.sft_token_sampler import SOURCES
from tasks.common import TaskMixture
from tasks.customjson import CustomJSON


REPEATS = {"gsm8k": 4, "mbpp": 8, "tinygsm": 1, "smoltalk": 1}
TARGETS = {
    "Exp34A": {"gsm8k": .30, "mbpp": .10, "tinygsm": .30, "smoltalk": .30},
    "Exp34B": {"gsm8k": .40, "mbpp": .10, "tinygsm": .30, "smoltalk": .20},
    "Exp34C": {"gsm8k": .30, "mbpp": .05, "tinygsm": .25, "smoltalk": .40},
}


def quantiles(lengths):
    ordered = sorted(lengths)
    if not ordered:
        raise ValueError("Empty training source")
    n = len(ordered)
    return {"min": ordered[0], "p50": ordered[(n - 1) // 2],
            "p90": ordered[math.ceil(.90 * n) - 1],
            "p99": ordered[math.ceil(.99 * n) - 1], "max": ordered[-1],
            "mean": sum(ordered) / n}


def shares(counts):
    total = sum(counts.values())
    return {source: counts.get(source, 0) / total if total else 0.0 for source in SOURCES}


def load_training_sources(base_dir):
    tasks, manifests = {}, {}
    for source in SOURCES:
        root = Path(base_dir) / "data" / "sft" / source
        manifest_path, train_path = root / "manifest.json", root / "train.jsonl"
        if not manifest_path.is_file() or not train_path.is_file():
            raise FileNotFoundError(f"Missing prepared training input for {source}: {root}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        task = CustomJSON(str(train_path))
        if manifest["counts"]["train"] != len(task):
            raise ValueError(f"Manifest/train.jsonl row mismatch for {source}")
        tasks[source] = task
        manifests[source] = {"fingerprint": manifest["fingerprint"],
                             "train_rows": len(task)}
    return tasks, manifests


def census(base_dir, tokenizer, *, max_seq_len=1024, device_batch_size=32,
           batch_size=512, buffer_size=100, progress=False, prefix_steps=0):
    if max_seq_len < 1 or device_batch_size < 1 or batch_size % device_batch_size:
        raise ValueError("Invalid packing or batch configuration")
    row_capacity = max_seq_len + 1
    tasks, manifests = load_training_sources(base_dir)
    unique = {}
    # Rendering with a high limit uses the fixed tokenizer's exact formatter and
    # mask; slicing below reproduces render_conversation(max_tokens=row_capacity).
    for source in SOURCES:
        lengths, truncated_lengths = [], []
        full_tokens = full_supervised = kept_tokens = kept_supervised = truncated = 0
        metrics = []
        for index in range(len(tasks[source])):
            ids, mask = tokenizer.render_conversation(tasks[source][index], max_tokens=2**31 - 1)
            if len(ids) != len(mask) or not ids or ids[0] != tokenizer.get_bos_token_id() or mask[0]:
                raise ValueError(f"Unexpected official tokenization for {source}:{index}")
            length, supervised = min(len(ids), row_capacity), sum(mask[:row_capacity])
            metrics.append((length, supervised))
            lengths.append(len(ids))
            truncated_lengths.append(length)
            full_tokens += len(ids)
            full_supervised += sum(mask)
            kept_tokens += length
            kept_supervised += supervised
            truncated += len(ids) > row_capacity
        unique[source] = {
            "examples": len(metrics), "full_rendered_tokens": full_tokens,
            "full_non_loss_tokens": full_tokens - full_supervised,
            "full_supervised_tokens": full_supervised,
            "truncated_rendered_tokens": kept_tokens,
            "truncated_non_loss_tokens": kept_tokens - kept_supervised,
            "truncated_supervised_tokens": kept_supervised,
            "examples_truncated": truncated,
            "truncation_frequency": truncated / len(metrics),
            "full_length_distribution": quantiles(lengths),
            "truncated_length_distribution": quantiles(truncated_lengths),
            "_metrics": metrics,
        }
        if progress:
            print(f"Rendered {source}: {len(metrics):,} unique training examples", flush=True)

    mixture = TaskMixture([tasks[source] for source in SOURCES for _ in range(REPEATS[source])])
    task_sources = [source for source in SOURCES for _ in range(REPEATS[source])]
    expected_size = sum(len(tasks[source]) * REPEATS[source] for source in SOURCES)
    assert len(mixture) == expected_size
    nominal = {source: {
        "entries": unique[source]["examples"] * REPEATS[source],
        "rendered_tokens": unique[source]["truncated_rendered_tokens"] * REPEATS[source],
        "non_loss_tokens": unique[source]["truncated_non_loss_tokens"] * REPEATS[source],
        "supervised_tokens": unique[source]["truncated_supervised_tokens"] * REPEATS[source],
    } for source in SOURCES}

    # Replicate chat_sft's 100-conversation best-fit buffer and wrap-on-fetch.
    # Only lengths and masks are needed: the token IDs cannot alter a fit decision.
    buffer = []
    cursor = consumed = fetched = 0
    trained_tokens = {source: Counter() for source in SOURCES}
    trained_exposure = {source: Counter() for source in SOURCES}
    trained_rows = trained_padding = trained_target_non_loss = 0
    emitted = 0
    threshold_microbatch = None
    prefix_rows = []

    def fetch():
        nonlocal cursor, fetched
        position = int(mixture.order[cursor])
        task_index = int(mixture.starts.searchsorted(position, side="right")) - 1
        source = task_sources[task_index]
        local_index = position - int(mixture.starts[task_index])
        length, supervised = unique[source]["_metrics"][local_index]
        cursor = (cursor + 1) % expected_size
        fetched += 1
        return (source, local_index, length, supervised)

    def next_microbatch():
        nonlocal consumed, emitted, threshold_microbatch
        family_counts = {source: Counter() for source in SOURCES}
        exposure = {source: Counter() for source in SOURCES}
        padding = 0
        for _ in range(device_batch_size):
            row_length = 0
            capture = len(prefix_rows) < prefix_steps * batch_size
            if capture:
                prefix_rows.append([])
            while row_length < row_capacity:
                while len(buffer) < buffer_size:
                    buffer.append(fetch())
                remaining = row_capacity - row_length
                best_index, best_length = -1, 0
                for i, (_, _, length, _) in enumerate(buffer):
                    if length <= remaining and length > best_length:
                        best_index, best_length = i, length
                if best_index < 0:
                    padding += remaining
                    break
                source, local_index, length, supervised = buffer.pop(best_index)
                if capture:
                    prefix_rows[-1].append((SOURCES.index(source), local_index))
                family_counts[source]["entries"] += 1
                family_counts[source]["rendered_tokens"] += length
                family_counts[source]["supervised_tokens"] += supervised
                family_counts[source]["non_loss_tokens"] += length - supervised
                exposure[source][local_index] += 1
                consumed += 1
                row_length += length
        emitted += 1
        if threshold_microbatch is None and consumed >= expected_size:
            threshold_microbatch = emitted
        # Each row has exactly one unsupervised BOS at position zero. The row's
        # other non-loss tokens are target positions, plus padding targets.
        total_non_loss = sum(c["non_loss_tokens"] for c in family_counts.values())
        target_non_loss = total_non_loss - device_batch_size
        supervised = sum(c["supervised_tokens"] for c in family_counts.values())
        assert supervised + target_non_loss + padding == device_batch_size * max_seq_len
        return family_counts, exposure, padding, target_non_loss

    # chat_sft prefetches the first microbatch, then 16 at a time; once the
    # consumption flag is set it finishes the current optimizer step and stops.
    gradient_accumulation = batch_size // device_batch_size
    pending = next_microbatch()
    optimizer_steps = 0
    while threshold_microbatch is None:
        for _ in range(gradient_accumulation):
            counts, exposure, padding, target_non_loss = pending
            for source in SOURCES:
                trained_tokens[source].update(counts[source])
                trained_exposure[source].update(exposure[source])
            trained_rows += device_batch_size
            trained_padding += padding
            trained_target_non_loss += target_non_loss
            pending = next_microbatch()
        optimizer_steps += 1
    # If the threshold was crossed mid-step, this loop has already finished it.
    # If crossed in the final prefetch, the new batch is not trained.
    packed = {source: dict(trained_tokens[source]) for source in SOURCES}
    for source in SOURCES:
        for field in ("entries", "rendered_tokens", "non_loss_tokens", "supervised_tokens"):
            packed[source].setdefault(field, 0)
        packed[source]["distinct_examples"] = len(trained_exposure[source])
        packed[source]["effective_passes"] = packed[source]["entries"] / unique[source]["examples"]
        packed[source]["max_exposure_of_one_example"] = max(trained_exposure[source].values(), default=0)
        packed[source]["examples_seen_more_than_once"] = sum(v > 1 for v in trained_exposure[source].values())
        exposure_histogram = Counter(trained_exposure[source].values())
        exposure_histogram[0] = unique[source]["examples"] - len(trained_exposure[source])
        packed[source]["example_exposure_histogram"] = dict(sorted(exposure_histogram.items()))
        del unique[source]["_metrics"]

    total_supervised = sum(packed[source]["supervised_tokens"] for source in SOURCES)
    if progress:
        print(f"Packed {optimizer_steps:,} simulated optimizer steps from the original SFT mixture", flush=True)
    if not total_supervised or any(not unique[source]["truncated_supervised_tokens"] for source in SOURCES):
        raise ValueError("All four training sources need supervised tokens for target planning")
    plans = {}
    for name, target in TARGETS.items():
        plans[name] = {source: {
            "target_share": target[source],
            "target_supervised_tokens_at_original_volume": total_supervised * target[source],
            "estimated_full_source_passes": total_supervised * target[source] / unique[source]["truncated_supervised_tokens"]
            if unique[source]["truncated_supervised_tokens"] else None,
        } for source in SOURCES}
    # A moderate starting point limits MBPP to at most twice its original
    # eight passes, redistributing the remainder in Exp34C's 30:25:40 ratio.
    mbpp_cap = min(.05, 16 * unique["mbpp"]["truncated_supervised_tokens"] / total_supervised)
    moderate = {"mbpp": mbpp_cap}
    for source, weight in (("gsm8k", 30), ("tinygsm", 25), ("smoltalk", 40)):
        moderate[source] = (1 - mbpp_cap) * weight / 95
    recommendation = {
        "status": "provisional_census_based_planning_target_not_verified_after_repacking",
        "method": "Exp34C shape with MBPP capped at 16 full source passes (twice original exposure)",
        "supervised_token_shares": moderate,
        "estimated_full_source_passes": {source: total_supervised * moderate[source] /
            unique[source]["truncated_supervised_tokens"] for source in SOURCES},
    }
    result = {
        "status": "measured_training_only", "method": "official CustomJSON and tokenizer.render_conversation; original TaskMixture seed 42 and chat_sft best-fit packing",
        "configuration": {"mixture": REPEATS, "max_seq_len": max_seq_len,
                          "row_capacity": row_capacity, "device_batch_size": device_batch_size,
                          "batch_size": batch_size, "gradient_accumulation": gradient_accumulation,
                          "buffer_size": buffer_size, "ddp_world_size": 1, "num_iterations": -1},
        "manifests": manifests, "unique_training": unique, "nominal_mixture": nominal,
        "unique_shares": {field: shares({s: unique[s][field] for s in SOURCES})
                          for field in ("examples", "truncated_rendered_tokens", "truncated_supervised_tokens")},
        "nominal_shares": {field: shares({s: nominal[s][field] for s in SOURCES})
                           for field in ("entries", "rendered_tokens", "supervised_tokens")},
        "packed_trained": packed,
        "packed_shares": {field: shares({s: packed[s][field] for s in SOURCES})
                          for field in ("entries", "rendered_tokens", "supervised_tokens")},
        "packing": {"optimizer_steps": optimizer_steps, "trained_device_microbatches": optimizer_steps * gradient_accumulation,
                    "threshold_device_microbatch": threshold_microbatch,
                    "prefetched_device_microbatches": emitted - optimizer_steps * gradient_accumulation,
                    "rows": trained_rows, "target_slots": trained_rows * max_seq_len,
                    "supervised_target_tokens": total_supervised,
                    "non_loss_target_tokens": trained_target_non_loss,
                    "padding_target_tokens": trained_padding,
                    "padding_row_tokens": trained_padding,
                    "fetched_conversations": fetched, "packed_conversations_generated": consumed,
                    "note": "Prefetched untrained rows are excluded from packed_trained; mask[1:] and BOS padding follow chat_sft."},
        "target_feasibility": plans, "moderate_recommendation": recommendation,
        "limitations": ["Pass estimates hold the original supervised-token volume fixed; new source mixes change packing and step count.",
                        "The original loader may wrap prefetched examples near exhaustion; no training, validation or test data is read."],
    }
    if prefix_steps:
        # Re-render only the consumed prefix. Never include the last prefetch or
        # claim that these CPU-only data measurements are training diagnostics.
        from nanochat.sft_prefix_audit import PrefixAudit
        from nanochat.sft_token_sampler import plan_batch_examples, render_plan_batch
        if not 0 < prefix_steps <= optimizer_steps or len(prefix_rows) != prefix_steps * batch_size:
            raise ValueError("Insufficient complete SFT batches for prefix replay")
        plan = dict(rows=prefix_rows, max_seq_len=max_seq_len, device_batch_size=device_batch_size)
        audit = PrefixAudit(prefix_steps, prefix_steps, gradient_accumulation)
        for micro in range(prefix_steps * gradient_accumulation):
            x, y = render_plan_batch(plan, tasks, tokenizer, micro)
            audit.enqueue(plan_batch_examples(plan, tasks, tokenizer, micro))
            audit.consume(x, y)
        result["prefix_replay"] = {
            "evidence": "CPU replay of original best-fit training data only",
            "simulated_steps": prefix_steps, "consumed_microbatches": audit.consumed_microbatches,
            "target_slots": audit.target_slots, "supervised_targets": audit.supervised_targets,
            "source_examples": dict(audit.source_examples),
            "source_supervised_tokens": dict(audit.source_supervised_tokens),
            "xy_prefix_sha256": audit.prefix.hexdigest(),
            "data_fingerprints": {s: manifests[s]["fingerprint"] for s in SOURCES},
        }
    # CustomJSON keeps a lazy file handle for random access. Close it before a
    # fixture directory is removed or the command exits.
    for task in tasks.values():
        if task._file is not None:
            task._file.close()
            task._file = None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/exp34_sft_token_census.json")
    parser.add_argument("--replay-prefix", type=Path, help="Also reconstruct the 50-step Exp82 data prefix on CPU")
    args = parser.parse_args()
    base_dir = os.environ.get("NANOCHAT_BASE_DIR")
    if not base_dir:
        parser.error("NANOCHAT_BASE_DIR must point to existing prepared data and tokenizer")
    output = Path(args.output)
    if output.exists():
        parser.error(f"Refusing to overwrite existing census: {output}")
    if args.replay_prefix and (args.replay_prefix.exists() or args.replay_prefix.resolve() == output.resolve()):
        parser.error("Prefix replay requires a separate, unused output path")
    result = census(base_dir, get_tokenizer(), progress=True, prefix_steps=50 if args.replay_prefix else 0)
    digest = hashlib.sha256()
    with (Path(base_dir) / "tokenizer" / "tokenizer.pkl").open("rb") as tokenizer_file:
        for chunk in iter(lambda: tokenizer_file.read(1024 * 1024), b""):
            digest.update(chunk)
    result["tokenizer_sha256"] = digest.hexdigest()
    if args.replay_prefix:
        replay = result.pop("prefix_replay")
        replay["tokenizer_sha256"] = result["tokenizer_sha256"]
        args.replay_prefix.parent.mkdir(parents=True, exist_ok=True)
        with args.replay_prefix.open("x", encoding="utf-8") as stream:
            json.dump(replay, stream, indent=2, sort_keys=True)
            stream.write("\n")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {output}: {result['packing']['optimizer_steps']} simulated steps")
    print("Actual supervised-token shares:", result["packed_shares"]["supervised_tokens"])
    print("Provisional moderate target:", result["moderate_recommendation"]["supervised_token_shares"])


if __name__ == "__main__":
    main()
