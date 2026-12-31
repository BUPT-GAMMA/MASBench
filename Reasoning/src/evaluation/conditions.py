"""Mechanism configurations for Reasoning. No provider dependencies."""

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


TASK = "reasoning"
CONDITIONS = (
    Condition("reasoning", "base", "dialogue", "free", "partner"),
    Condition("reasoning", "protocol", "dialogue", "message", "partner"),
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
    return settings
