"""Mechanism configurations for Scheduling. No provider dependencies."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Condition:
    task: str
    name: str
    memory: str
    protocol: str
    routing: str
    preset: str = ""
    ablation: bool = False

    def describe(self) -> dict:
        return asdict(self)


TASK = "scheduling"
CONDITIONS = (
    Condition("scheduling", "base", "recent_dialogue", "free", "broadcast"),
    Condition("scheduling", "memory", "availability_and_state", "free", "broadcast"),
    Condition("scheduling", "memory_protocol", "availability_and_state", "phased", "broadcast"),
    Condition("scheduling", "cross_round", "state_only", "free", "broadcast", ablation=True),
    Condition(
        "scheduling", "memory_format", "availability_and_state", "format", "broadcast", ablation=True
    ),
)


def configurations(task: str) -> tuple[Condition, ...]:
    return tuple(c for c in CONDITIONS if c.task == task.lower())


def condition(task: str, name: str) -> Condition:
    for c in configurations(task):
        if name == c.name or (c.preset and c.preset == name):
            return c
    raise ValueError(
        f"Unknown condition {task}/{name}. Choose from "
        + ", ".join(c.name for c in configurations(task))
    )


def comparison_controls(settings, axis):
    # These two options only apply on the side that uses the corresponding memory.
    controls = dict(settings)
    if axis == "memory":
        controls.pop("recent_rounds", None)
        controls.pop("preprocessing_mode", None)
    return controls
