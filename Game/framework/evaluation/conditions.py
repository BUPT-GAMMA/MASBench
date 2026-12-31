"""Mechanism configurations for Game. No provider dependencies."""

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


TASK = "game"
# Routing controls channel availability. Free text is the default format and is
# dormant when routing is off. Opening a free-text channel changes only routing.
CONDITIONS = (
    Condition("game", "base", "none", "free", "off", "base"),
    Condition("game", "memory", "map", "free", "off", "stable_fair_memory_only"),
    Condition("game", "memory_random", "map", "free", "random", "stable_fair_all_random"),
    Condition("game", "memory_gate", "map", "free", "gate", "stable_fair_gate_llm"),
    Condition(
        "game",
        "memory_random_protocol",
        "map",
        "state_obs_msg",
        "random",
        "stable_fair_protocol_all_random",
    ),
    Condition(
        "game", "memory_gate_protocol", "map", "state_obs_msg", "gate", "stable_fair_protocol_gate_llm"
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
    from copy import deepcopy

    controls = deepcopy(settings)
    effective = controls.get("effective", {})
    if axis == "memory" and not controls.get("messages"):
        # Base and Memory both disable the channel. Dormant preset fields have no effect.
        controls["effective"] = {
            "runtime": {
                k: v
                for k, v in effective.get("runtime", {}).items()
                if k in ("message_phase_order", "message_phase_use_cached_obs", "messages_enabled")
            }
        }
    elif axis == "routing":
        # Channel activation and policy names are recorded in several places.
        # Preserve all other controls, including protocol, TTL and message limits.
        controls.pop("messages", None)
        effective.get("routing", {}).pop("disable_send", None)
        for part in ("runtime", "compat"):
            effective.get(part, {}).pop("messages_enabled", None)
        for part in ("routing", "protocol"):
            effective.get(part, {}).pop("single_message_prompt_mode", None)
    elif axis == "protocol":
        for key in ("protocol_v2_enabled", "protocol_v2_auto", "proto_v2_free_enable"):
            effective.get("protocol", {}).pop(key, None)
    return controls
