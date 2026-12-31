"""Compare two registered conditions on the same inputs and replicates."""

from __future__ import annotations

from collections import defaultdict
from itertools import chain

from .conditions import TASK, comparison_controls
from .results import TRANSPORT, aggregate, read_file, result_paths, mean_complete

# Measurements and outcomes can differ. Inputs, labels and score references cannot.
IDENTITY = (
    "source_index",
    "item_id",
    "question_group",
    "domain",
    "instance_sha256",
    "reference_score",
    "window_count",
    "view_size",
    "num_agents",
    "communication_size",
    "carrying_capacity",
)


def _index(rows):
    return {
        (r["instance_id"], r["run_id"]): (r["level"], *(r["metadata"].get(k) for k in IDENTITY))
        for r in rows
    }


def _delta(before, after):
    def difference(a, b):
        return None if a is None or b is None else b - a

    values = {
        k: difference(before[k], after[k])
        for k in (
            "score",
            "tok",
            "eff",
            "tok_fixed",
            "eff_fixed",
            "message_phase_visible",
            "message_phase_eff",
        )
    }
    if TASK == "game":
        for key in TRANSPORT:
            values[key] = difference(before[key], after[key])
    values["end_to_end_total"] = difference(
        before["end_to_end"]["total"], after["end_to_end"]["total"]
    )
    return values


def compare(left, right, *, expected_runs=None):
    """Preserve the complete paired denominator. No filter to a convenient intersection."""
    left, right = list(left), list(right)
    a, b = (aggregate(rows, expected_runs=expected_runs) for rows in (left, right))
    if any(record["condition"]["task"] != TASK for record in (a, b)):
        raise ValueError(f"Expected {TASK} runs")
    if a["accounting"] != b["accounting"]:
        raise ValueError("Different accounting versions")
    if a["model"] != b["model"] or a["dataset"] != b["dataset"]:
        raise ValueError("Different models or datasets")
    if _index(left) != _index(right):
        raise ValueError("Different instance IDs, repeat IDs, inputs or score references")
    changed = [
        k for k in ("memory", "protocol", "routing") if a["condition"][k] != b["condition"][k]
    ]
    if len(changed) != 1:
        raise ValueError("Select two distinct conditions differing in one mechanism")
    axis = changed[0]
    controls = [comparison_controls(record["settings"], axis) for record in (a, b)]
    if controls[0] != controls[1]:
        raise ValueError("Different controls. Check model settings, budget and fixed mechanisms")
    if not all("generation" in record["settings"] for record in (a, b)):
        raise ValueError("Generation settings are required for a paired comparison")
    scores = defaultdict(list)
    for row in left:
        scores[row["instance_id"]].append(-row["score"])
    for row in right:
        scores[row["instance_id"]].append(row["score"])
    signs = [mean_complete(group) for group in scores.values()]
    return dict(
        mechanism=axis,
        baseline=a,
        variant=b,
        paired_instances=len(signs),
        paired_runs=len(left),
        instance_outcomes=dict(
            improved=sum(x > 0 for x in signs),
            tied=sum(x == 0 for x in signs),
            declined=sum(x < 0 for x in signs),
        ),
        delta=_delta(a["overall"], b["overall"]),
        delta_by_level={k: _delta(values, b["by_level"][k]) for k, values in a["by_level"].items()},
    )


def compare_files(baseline, variant, *, expected_runs=None):
    def load(path):
        return chain.from_iterable(read_file(file) for file in result_paths([path]))

    return compare(load(baseline), load(variant), expected_runs=expected_runs)
