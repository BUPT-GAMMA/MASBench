"""Rescore a saved Reasoning run offline, preserving its source file."""

import argparse
import json
from pathlib import Path

from .metrics import rescore_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Saved run JSON with samples")
    parser.add_argument("--output", required=True, type=Path, help="New output JSON path")
    args = parser.parse_args()
    with args.input.open(encoding="utf-8") as source:
        saved = json.load(source)
    if "measurement" in saved and saved.get("num_samples_actual") != len(saved.get("samples", [])):
        parser.error("Incomplete checkpoint. Resume the run before rescoring.")
    result = rescore_run(saved)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.output.open("x", encoding="utf-8") as target:
            json.dump(result, target, ensure_ascii=False, indent=2, allow_nan=False)
            target.write("\n")
    except FileExistsError:
        parser.error(f"{args.output} already exists. Choose a new output path.")
    print(
        json.dumps(
            {
                key: value
                for key, value in result.items()
                if key
                in (
                    "metrics_version",
                    "num_samples_completed",
                    "num_samples_actual",
                    "num_unanswered",
                    "score",
                    "average_comm_tokens",
                    "eff",
                    "metrics_by_level",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
