"""Training-only SFT difficulty features and deterministic minibatch ordering."""

import ast
import bisect
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch


class InventoryExhausted(Exception):
    """A one-pass SFT source cannot fill another complete device microbatch."""

    def __init__(self, partial_rows=0, partial_examples=0):
        self.partial_rows = partial_rows
        self.partial_examples = partial_examples
        super().__init__(f"SFT inventory ended with {partial_rows} incomplete microbatch rows")


def complete_optimizer_steps(available_microbatches, grad_accum_steps, requested_steps):
    """Use each complete optimizer batch at most once; cap at the requested horizon."""
    if grad_accum_steps <= 0 or requested_steps <= 0 or available_microbatches < 0:
        raise ValueError("Invalid SFT inventory horizon")
    steps = min(requested_steps, available_microbatches // grad_accum_steps)
    return steps, available_microbatches - steps * grad_accum_steps


def family_for_index(dataset, index):
    position = int(dataset.order[index])
    task_index = bisect.bisect_right(dataset.starts, position) - 1
    task = dataset.tasks[task_index]
    local_index = position - int(dataset.starts[task_index])
    if hasattr(task, "task"):
        local_index = task.start + local_index * task.step
        task = task.task
    family = Path(task.filepath).parent.name
    return family, f"{family}:{local_index}"


def difficulty(conversation, family):
    """Structural proxy from a built training answer, never from evaluation data."""
    if family == "smoltalk":
        return 0.0  # neutral; conversational quality has no reliable structural metric
    answer = " ".join(
        part.get("text", "") if isinstance(part, dict) else str(part)
        for message in conversation["messages"] if message["role"] == "assistant"
        for part in (message["content"] if isinstance(message["content"], list) else [message["content"]])
    )
    if family == "gsm8k":
        tool_calls = sum(part.get("type") == "python"
                         for message in conversation["messages"] if message["role"] == "assistant"
                         for part in (message["content"] if isinstance(message["content"], list) else [])
                         if isinstance(part, dict))
        return 3 * tool_calls + 2 * answer.count("\n") + sum(answer.count(op) for op in "+-*/")
    code = answer.split("```python", 1)[-1].split("```", 1)[0]
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 0.0
    operations = sum(isinstance(node, (ast.BinOp, ast.UnaryOp, ast.Compare, ast.Call, ast.Assign, ast.AugAssign)) for node in ast.walk(tree))
    branches = sum(isinstance(node, (ast.If, ast.IfExp, ast.For, ast.While, ast.Try, ast.Match)) for node in ast.walk(tree))
    return float(operations + 3 * branches)


def _percentiles(row_features):
    values = defaultdict(list)
    for features in row_features:
        for family, score, _weight, _identity in features:
            if family != "smoltalk":
                values[family].append(score)
    for family in values:
        values[family].sort()
    row_scores, row_families = [], []
    for features in row_features:
        weighted = Counter()
        for family, score, weight, _identity in features:
            weighted[family] += weight
        denominator = sum(weight for _family, _score, weight, _identity in features)
        row_scores.append(sum((0.5 if family == "smoltalk" else
                               (bisect.bisect_left(values[family], score) + bisect.bisect_right(values[family], score)) / (2 * len(values[family]))) * weight
                              for family, score, weight, _identity in features) / max(1, denominator))
        row_families.append(max(weighted, key=weighted.get) if weighted else "smoltalk")
    return row_scores, row_families


def build_order(row_features, batch_size, seed=42):
    """Keep fixed batches and stratify their dominant task family."""
    if len(row_features) % batch_size:
        raise ValueError("Inventory must contain complete optimizer minibatches")
    scores, families = _percentiles(row_features)
    queues = defaultdict(list)
    for index, (family, score) in enumerate(zip(families, scores)):
        queues[family].append(index)
    for family in queues:
        queues[family].sort(key=lambda index: (scores[index], index))
    total = len(scores)
    sizes = {family: len(indices) for family, indices in queues.items()}
    used = Counter()
    ordered_rows = []
    for slot in range(total):
        family = max((name for name in sorted(queues) if used[name] < sizes[name]),
                     key=lambda name: (slot + 1) * sizes[name] / total - used[name])
        ordered_rows.append(queues[family][used[family]])
        used[family] += 1
    n_batches = total // batch_size
    batch_scores = [sum(scores[index] for index in ordered_rows[i * batch_size:(i + 1) * batch_size]) / batch_size
                    for i in range(n_batches)]
    return ordered_rows, batch_scores, families


def minibatch_orders(n_batches, seed=42):
    natural = list(range(n_batches))
    shuffled = natural.copy()
    random.Random(seed).shuffle(shuffled)
    return {"easy": natural, "hard": natural[::-1], "random": shuffled}


def inventory_hash(inputs, targets, ordered_rows, batch_size):
    """Hash every fixed minibatch in canonical order, independent of presentation."""
    digest = hashlib.sha256()
    for start in range(0, len(ordered_rows), batch_size):
        indices = torch.tensor(ordered_rows[start:start + batch_size], dtype=torch.long)
        digest.update(inputs.index_select(0, indices).contiguous().numpy().tobytes())
        digest.update(targets.index_select(0, indices).contiguous().numpy().tobytes())
    return digest.hexdigest()
