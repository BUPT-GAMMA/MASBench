"""Offline consistency check for Reasoning."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets import verify_release


def check():
    meta = verify_release()
    print(
        "Reasoning",
        meta["instances"],
        "instances,",
        meta["question_groups"],
        "question groups,",
        meta["files"]["test.json"]["instances"],
        "default test rows",
        meta["files"]["test.json"]["evaluation_groups"],
        "source levels",
        meta["files"]["test.json"]["levels"],
        flush=True,
    )


if __name__ == "__main__":
    check()
