"""Offline consistency check for Game."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from max_score_solver import compute_max_score


def check():
    sizes, references = Counter(), {}
    for path in sorted((ROOT / "custom_map").glob("*.json")):
        doc = json.loads(path.read_bytes())
        width, height = doc["map"]["width"], doc["map"]["height"]
        sizes[(width, height)] += 1
        if not path.stem.startswith(f"{width}x{height}_"):
            raise ValueError(f"Mislabeled map {path}")
        reference = compute_max_score(doc, rounds=50)["max_score"]
        if reference <= 0:
            raise ValueError(f"No positive normalization reference for {path}")
        references[path.name] = reference
    if sizes != {(15, 15): 50, (18, 18): 50}:
        raise ValueError("Unexpected map sizes")
    print(
        "Game",
        len(references),
        "maps, 50-round reference range",
        min(references.values()),
        max(references.values()),
        flush=True,
    )


if __name__ == "__main__":
    check()
