"""Offline consistency check for Scheduling."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scheduling.scoring import Scenario


def check():
    base = ROOT / "meeting" / "minutes_10" / "5days"
    scenarios = [Scenario.load(plan.parent) for plan in sorted(base.glob("*/*/task_plans"))]
    counts = Counter(len(s.solutions) for s in scenarios)
    if counts != {2: 40, 3: 60, 4: 60, 5: 40} or len({s.digest for s in scenarios}) != 200:
        raise ValueError("Changed scenario distribution")
    for s in scenarios:
        if int(s.path.parent.name) != len(s.solutions):
            raise ValueError(f"Incorrect window count in {s.path}")
    print(
        "Scheduling",
        len(scenarios),
        "sets of five calendars, feasible windows",
        dict(counts),
        flush=True,
    )


if __name__ == "__main__":
    check()
