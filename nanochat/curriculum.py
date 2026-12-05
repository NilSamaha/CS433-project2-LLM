"""Optional pretraining mixture schedules. No data or optimizer state is reset at boundaries."""

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class MixtureStage:
    steps: int
    mixture: tuple[tuple[str, float], ...]


def load_mixture_schedule(path, total_steps, load_mixture):
    """Validate a stage plan using the normal manifest-checked mixture parser."""
    with open(path, encoding="utf-8") as stream:
        raw = json.load(stream)
    stages = []
    names = None
    for entry in raw["stages"]:
        steps = entry["steps"]
        if type(steps) is not int or steps <= 0:
            raise ValueError("Curriculum stage steps must be positive integers")
        mixture = tuple(load_mixture(entry["sources"]))
        source_names = {name for name, _ in mixture}
        if names is not None and source_names != names:
            raise ValueError("Every stage must use the same built sources")
        names = source_names
        stages.append(MixtureStage(steps, mixture))
    if not stages or sum(stage.steps for stage in stages) != total_steps:
        raise ValueError("Curriculum stage steps must sum to --num-iterations")
    return tuple(stages)


def stage_for_step(stages, step):
    boundary = 0
    for index, stage in enumerate(stages):
        boundary += stage.steps
        if step < boundary:
            return index
    return len(stages) - 1
