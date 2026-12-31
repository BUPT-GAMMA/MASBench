"""Allow running the same tests from this task or the repository root."""

from pathlib import Path
import sys

task = str(Path(__file__).resolve().parents[1])
if task not in sys.path:
    sys.path.insert(0, task)
