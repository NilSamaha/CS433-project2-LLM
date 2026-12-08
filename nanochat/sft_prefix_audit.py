"""Optional, read-only audit of SFT minibatches actually used for updates.

The data loader may prefetch one unused microbatch. Enqueued source records are
counted only when the training loop consumes the matching x/y tensors.
"""

from collections import Counter, deque
import hashlib
import json


def stop_horizon(num_iterations, stop_after_iterations):
    """Separate the optimizer-update stop from the LR schedule horizon."""
    if stop_after_iterations is None:
        return num_iterations
    if num_iterations <= 0 or not 0 < stop_after_iterations <= num_iterations:
        raise ValueError("--stop-after-iterations requires 0 < stop <= --num-iterations")
    return stop_after_iterations


def lr_progress(microbatch_index, schedule_iterations, grad_accum_steps):
    if schedule_iterations <= 0 or grad_accum_steps <= 0:
        raise ValueError("A positive explicit LR schedule and accumulation are required")
    return microbatch_index / (schedule_iterations * grad_accum_steps)


class PrefixAudit:
    def __init__(self, schedule_iterations, stop_iterations, grad_accum_steps, seed=42):
        self.schedule_iterations = schedule_iterations
        self.stop_iterations = stop_iterations
        self.grad_accum_steps = grad_accum_steps
        self.seed = seed
        self.queued = deque()
        self.prefix = hashlib.sha256()
        self.step_digest = hashlib.sha256()
        self.step_records = []
        self.source_examples = Counter()
        self.source_rendered_tokens = Counter()
        self.source_supervised_tokens = Counter()
        self.sample_multiplicities = Counter()
        self.target_slots = 0
        self.supervised_targets = 0
        self.consumed_microbatches = 0
        self.initial_lrs = None
        self.optimizer_kinds = None
        self.rng_state_sha256 = None
        self.pending_lr = None

    def enqueue(self, examples):
        """examples: (source, identity, rendered_tokens, loss-mask tokens)."""
        self.queued.append(tuple(examples))

    def consume(self, x, y):
        if not self.queued:
            raise ValueError("No matching source record for consumed SFT microbatch")
        examples = self.queued.popleft()
        # Tensor bytes include the actual masked targets (-1), not just source IDs.
        pair = hashlib.sha256()
        for label, tensor in ((b"x", x), (b"y", y)):
            array = tensor.detach().to("cpu").contiguous().numpy()
            pair.update(label)
            pair.update(str((array.shape, array.dtype)).encode())
            pair.update(array.tobytes())
        digest = pair.digest()
        self.prefix.update(digest)
        self.step_digest.update(digest)
        self.target_slots += y.numel()
        active = int((y != -1).sum().item())
        self.supervised_targets += active
        if sum(item[3] for item in examples) != active:
            raise ValueError("Source loss masks do not equal the consumed target mask")
        for source, identity, rendered, supervised in examples:
            self.source_examples[source] += 1
            self.source_rendered_tokens[source] += rendered
            self.source_supervised_tokens[source] += supervised
            self.sample_multiplicities[identity] += 1
        self.consumed_microbatches += 1

    def record_applied_lr(self, step, multiplier, muon_momentum, groups, boundary_multiplier):
        """Capture group LRs after assignment, immediately before optimizer.step()."""
        if self.pending_lr is not None:
            raise ValueError("An SFT update was not completed before recording another LR")
        if self.consumed_microbatches != step * self.grad_accum_steps:
            raise ValueError("SFT update has not consumed its complete minibatch")
        group_lrs = [float(group["lr"]) for group in groups]
        if len(group_lrs) != len(self.initial_lrs):
            raise ValueError("Optimizer group count changed during SFT")
        for initial, applied in zip(self.initial_lrs, group_lrs):
            if abs(applied - initial * multiplier) > 1e-12 * max(1.0, abs(applied)):
                raise ValueError("Applied optimizer LR differs from recorded multiplier")
        self.pending_lr = {"step": step, "applied_lr_multiplier": float(multiplier),
                           "applied_group_lrs": group_lrs,
                           "theoretical_boundary_lr_multiplier": float(boundary_multiplier),
                           "muon_momentum": float(muon_momentum)}

    def finish_step(self, step):
        if self.consumed_microbatches != step * self.grad_accum_steps:
            raise ValueError("SFT audit optimizer-update boundary is incomplete")
        if self.pending_lr is None or self.pending_lr["step"] != step:
            raise ValueError("Applied LR was not recorded before this optimizer update")
        self.step_records.append({**self.pending_lr, "xy_sha256": self.step_digest.hexdigest()})
        self.pending_lr = None
        self.step_digest = hashlib.sha256()

    def summary(self):
        multiplicities = sorted(self.sample_multiplicities.items())
        return {"schedule_iterations": self.schedule_iterations,
                "stop_iterations": self.stop_iterations,
                "grad_accum_steps": self.grad_accum_steps, "seed": self.seed,
                "optimizer_updates": len(self.step_records),
                "consumed_microbatches": self.consumed_microbatches,
                "prefetched_unconsumed_microbatches": len(self.queued),
                "xy_prefix_sha256": self.prefix.hexdigest(),
                "sample_multiplicities_sha256": hashlib.sha256(
                    json.dumps(multiplicities).encode()).hexdigest(),
                "source_examples": dict(self.source_examples),
                "source_rendered_tokens": dict(self.source_rendered_tokens),
                "source_supervised_tokens": dict(self.source_supervised_tokens),
                "target_slots": self.target_slots,
                "supervised_targets": self.supervised_targets,
                "nonloss_targets_including_padding": self.target_slots - self.supervised_targets,
                "initial_lrs": self.initial_lrs,
                "optimizer_kinds": self.optimizer_kinds,
                "rng_state_sha256": self.rng_state_sha256,
                "last_applied_lr_multiplier": (self.step_records[-1]["applied_lr_multiplier"]
                                               if self.step_records else None),
                "checkpoint_boundary_lr_multiplier": (self.step_records[-1]["theoretical_boundary_lr_multiplier"]
                                                       if self.step_records else None),
                "steps": list(self.step_records)}
