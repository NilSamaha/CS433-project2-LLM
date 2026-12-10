"""Optional, deterministic packed SFT inventory controlled by supervised tokens.

This module only reads prepared training conversations. Planning is CPU-only;
chat_sft can later replay the exact row references after the plan is checked.
"""

from collections import Counter
import hashlib
import json
import random

SOURCES = ("gsm8k", "mbpp", "tinygsm", "smoltalk")


def _seed(seed, source, epoch):
    return int.from_bytes(hashlib.sha256(f"{seed}:{source}:{epoch}".encode()).digest()[:8], "big")


def example_metrics(tokenizer, conversation, row_capacity):
    ids, mask = tokenizer.render_conversation(conversation, max_tokens=row_capacity)
    if not ids or ids[0] != tokenizer.get_bos_token_id() or mask[0] or len(ids) != len(mask):
        raise ValueError("Unexpected official conversation rendering")
    user_start = tokenizer.encode_special("<|user_start|>")
    user_end = tokenizer.encode_special("<|user_end|>")
    prompt = 1  # BOS; user messages are prompt tokens, including their markers.
    in_user = False
    for token in ids[1:]:
        if token == user_start:
            in_user = True
        if in_user:
            prompt += 1
        if token == user_end:
            in_user = False
    supervised = sum(mask)
    other_non_loss = len(ids) - supervised - prompt
    if other_non_loss < 0:
        raise ValueError("Prompt and supervision counts exceed rendered length")
    return (len(ids), supervised, prompt, other_non_loss)


class SourcePool:
    def __init__(self, source, metrics, seed, buffer_size, max_passes=None):
        self.source, self.metrics, self.seed = source, metrics, seed
        self.buffer_size, self.max_passes = buffer_size, max_passes
        self.buffer = []
        self.epoch, self.position = 0, 0
        self.order = []
        self.exposure = Counter()
        self.zero_supervision = sum(item[1] == 0 for item in metrics)

    def _next(self):
        while True:
            if self.position == len(self.order):
                if self.max_passes is not None and self.epoch >= self.max_passes:
                    return None
                self.epoch += 1
                self.order = list(range(len(self.metrics)))
                random.Random(_seed(self.seed, self.source, self.epoch)).shuffle(self.order)
                self.position = 0
            index = self.order[self.position]
            self.position += 1
            if self.metrics[index][1] > 0:
                return index

    def refill(self):
        while len(self.buffer) < self.buffer_size:
            index = self._next()
            if index is None:
                break
            self.buffer.append(index)

    def best_fit(self, remaining):
        self.refill()
        best_pos, best_length = None, 0
        for pos, index in enumerate(self.buffer):
            length = self.metrics[index][0]
            if best_length < length <= remaining:
                best_pos, best_length = pos, length
        return best_pos

    def pop(self, pos):
        index = self.buffer.pop(pos)
        self.exposure[index] += 1
        return index


def build_plan(tasks, tokenizer, target_shares, *, steps=85, batch_size=512,
               device_batch_size=32, max_seq_len=1024, seed=42,
               buffer_size=100, mbpp_max_passes=16, tolerance=.005,
               cache=None):
    """Plan fixed training slots; no model, optimizer, validation or test data."""
    if set(target_shares) != set(SOURCES) or any(v <= 0 for v in target_shares.values()):
        raise ValueError("Positive targets for all four SFT sources are required")
    if abs(sum(target_shares.values()) - 1) > 1e-9:
        raise ValueError("Supervised-token target shares must sum to one")
    if steps <= 0 or batch_size <= 0 or device_batch_size <= 0 or batch_size % device_batch_size:
        raise ValueError("Invalid fixed training horizon or batch sizes")
    row_capacity = max_seq_len + 1
    if cache is None:
        cache = {source: [example_metrics(tokenizer, tasks[source][i], row_capacity)
                          for i in range(len(tasks[source]))] for source in SOURCES}
    if any(not cache[source] or all(item[1] == 0 for item in cache[source]) for source in SOURCES):
        raise ValueError("Each target source must contain loss-bearing training examples")
    pools = {source: SourcePool(source, cache[source], seed, buffer_size,
                               mbpp_max_passes if source == "mbpp" else None)
             for source in SOURCES}
    family = {source: Counter() for source in SOURCES}
    rows = []
    padding = empty_rows = zero_loss_rows = prompt_targets = other_non_loss = 0
    for _ in range(steps * batch_size):
        row, content, row_supervised, row_prompt, row_other = [], 0, 0, 0, 0
        while content < row_capacity:
            remaining = row_capacity - content
            # Lowest weighted progress has the largest current token deficit.
            priority = sorted(SOURCES, key=lambda source:
                              (family[source]["supervised_tokens"] / target_shares[source], SOURCES.index(source)))
            selection = None
            for source in priority:
                pos = pools[source].best_fit(remaining)
                if pos is not None:
                    selection = source, pos
                    break
            if selection is None:
                break
            source, pos = selection
            index = pools[source].pop(pos)
            length, supervised, prompt, other = cache[source][index]
            row.append((SOURCES.index(source), index))
            content += length
            row_supervised += supervised
            row_prompt += prompt
            row_other += other
            family[source]["entries"] += 1
            family[source]["rendered_tokens"] += length
            family[source]["supervised_tokens"] += supervised
            family[source]["prompt_tokens"] += prompt
            family[source]["other_non_loss_tokens"] += other
        rows.append(row)
        if not row:
            empty_rows += 1
        if not row_supervised:
            zero_loss_rows += 1
        # Only the first BOS in a row is excluded from target positions.
        prompt_targets += row_prompt - (1 if row else 0)
        other_non_loss += row_other
        padding += row_capacity - content if row else max_seq_len

    target_slots = steps * batch_size * max_seq_len
    supervised_total = sum(family[source]["supervised_tokens"] for source in SOURCES)
    if supervised_total + prompt_targets + other_non_loss + padding != target_slots:
        raise AssertionError("Packed target-slot accounting mismatch")
    actual_shares = {source: family[source]["supervised_tokens"] / supervised_total
                     if supervised_total else 0.0 for source in SOURCES}
    deviations = {source: actual_shares[source] - target_shares[source] for source in SOURCES}
    exposure = {source: {
        "unique_examples": len(cache[source]),
        "examples_used": len(pools[source].exposure),
        "mean_passes_over_all_unique_examples": family[source]["entries"] / len(cache[source]),
        "mean_exposure_among_used_examples": family[source]["entries"] / len(pools[source].exposure)
        if pools[source].exposure else 0,
        "max_exposure": max(pools[source].exposure.values(), default=0),
        "exposure_histogram": dict(sorted((Counter(pools[source].exposure.values()) +
            Counter({0: len(cache[source]) - len(pools[source].exposure)})).items())),
        "zero_supervision_examples_excluded": pools[source].zero_supervision,
    } for source in SOURCES}
    digest = rows_sha256(rows)
    feasible = (not empty_rows and not zero_loss_rows and
                exposure["mbpp"]["max_exposure"] <= mbpp_max_passes and
                max(abs(value) for value in deviations.values()) <= tolerance)
    return {
        "status": "feasible" if feasible else "needs_revision",
        "target_shares": target_shares, "actual_supervised_shares": actual_shares,
        "share_deviation": deviations, "share_tolerance": tolerance,
        "steps": steps, "batch_size": batch_size, "device_batch_size": device_batch_size,
        "max_seq_len": max_seq_len, "seed": seed, "buffer_size": buffer_size,
        "mbpp_max_passes": mbpp_max_passes, "rows_sha256": digest,
        "training_target_slots": target_slots, "supervised_target_tokens": supervised_total,
        "prompt_target_tokens": prompt_targets, "other_non_loss_target_tokens": other_non_loss,
        "padding_target_tokens": padding, "padding_fraction": padding / target_slots,
        "supervised_fraction": supervised_total / target_slots,
        "non_padding_fraction": 1 - padding / target_slots,
        "empty_rows": empty_rows, "zero_loss_rows": zero_loss_rows,
        "families": {source: dict(family[source]) for source in SOURCES},
        "exposure": exposure, "rows": rows,
    }


def rows_sha256(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def render_plan_batch(plan, tasks, tokenizer, microbatch_index):
    """Replay one planned microbatch with chat_sft's shifted target mask."""
    import torch
    start = microbatch_index * plan["device_batch_size"]
    end = start + plan["device_batch_size"]
    row_capacity = plan["max_seq_len"] + 1
    bos = tokenizer.get_bos_token_id()
    inputs, targets = [], []
    for row_refs in plan["rows"][start:end]:
        ids, mask = [], []
        for source_id, index in row_refs:
            part_ids, part_mask = tokenizer.render_conversation(
                tasks[SOURCES[source_id]][index], max_tokens=row_capacity)
            ids.extend(part_ids)
            mask.extend(part_mask)
        if len(ids) > row_capacity:
            raise ValueError("Planned row exceeded context length")
        padding = row_capacity - len(ids)
        ids.extend([bos] * padding)
        mask.extend([0] * padding)
        inputs.append(ids[:-1])
        targets.append([token if selected else -1 for token, selected in zip(ids[1:], mask[1:])])
    if len(inputs) != plan["device_batch_size"]:
        raise ValueError("Incomplete planned device microbatch")
    return torch.tensor(inputs, dtype=torch.int32), torch.tensor(targets, dtype=torch.int64)


def plan_batch_examples(plan, tasks, tokenizer, microbatch_index):
    """Passive source records for the exact rows replayed by render_plan_batch."""
    start = microbatch_index * plan["device_batch_size"]
    examples = []
    for row in plan["rows"][start:start + plan["device_batch_size"]]:
        for source_id, index in row:
            source = SOURCES[source_id]
            length, supervised, _, _ = example_metrics(tokenizer, tasks[source][index], plan["max_seq_len"] + 1)
            examples.append((source, f"{source}:{index}", length, supervised))
    return examples
