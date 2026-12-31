"""CSV companion for the shared JSON summaries."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from .usage import API_METHODS
from .results import TRANSPORT, aggregate, efficiency, group_key, read_file, result_paths


def _labels(row):
    return {
        "task": row["condition"]["task"],
        "config": row["condition"]["name"],
        "model": json.dumps(row["model"]) if isinstance(row["model"], list) else row["model"],
        "dataset": row["dataset"],
        "accounting": row["usage"]["version"] if "usage" in row else row["accounting"],
        "fixed_encoding": (
            row["usage"].get("fixed_encoding") if "usage" in row else row["fixed_encoding"]
        ),
        "settings": json.dumps(row["settings"], sort_keys=True, separators=(",", ":")),
    }


def _write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(task, origins, output, raw_output, expected_runs=None):
    """Write the same equal-instance statistics as 'python run.py summarize'."""
    groups, details = defaultdict(list), []
    for path in result_paths(origins):
        for run in read_file(path):
            if run["condition"]["task"] != task:
                raise ValueError(f"{path} is not a {task} result")
            groups[group_key(run)].append(run)
            usage = run["usage"]
            cost = usage["communication"]
            transport = {}
            if task == "game":
                transport = {k: run["metadata"].get("transport", {}).get(k) for k in TRANSPORT}
            details.append(
                dict(
                    **_labels(run),
                    **transport,
                    file=str(path),
                    instance=run["instance_id"],
                    run=run["run_id"],
                    level=run["level"],
                    score=run["score"],
                    tok=cost,
                    eff=efficiency(run["score"], cost),
                    tok_fixed=usage.get("fixed_communication"),
                    eff_fixed=efficiency(run["score"], usage.get("fixed_communication")),
                    api_messages=sum(m["method"] in API_METHODS for m in usage["messages"]),
                    fallback_messages=usage.get("fallback_messages", 0),
                    sent_messages=usage["message_count"],
                    missing_messages=usage["missing_messages"],
                    message_phase_visible=usage["message_phase"]["visible"],
                    **{"end_to_end_" + k: v for k, v in usage["end_to_end"].items()},
                )
            )
    if not groups:
        raise ValueError("No completed runs")
    summaries = []
    for _, group in sorted(groups.items()):
        stats = aggregate(group, expected_runs=expected_runs)
        for level, data in [("overall", stats["overall"]), *stats["by_level"].items()]:
            summaries.append(
                dict(
                    **_labels(stats),
                    level=level,
                    **{k: v for k, v in data.items() if k != "end_to_end"},
                    **{"end_to_end_" + k: v for k, v in data["end_to_end"].items()},
                )
            )
    outputs = {Path(output).resolve(), Path(raw_output).resolve()}
    if len(outputs) != 2 or outputs.intersection(Path(row["file"]).resolve() for row in details):
        raise ValueError("CSV output paths must be distinct from each other and all input files")
    _write(raw_output, details)
    _write(output, summaries)


def cli(task, default_root, filename):
    """Every native task command exposes the same options and two CSV files."""
    import argparse

    parser = argparse.ArgumentParser(description=f"Export {task} scores and API usage to CSV")
    parser.add_argument(
        "--logs-root",
        "--scan",
        "--results-root",
        action="append",
        dest="roots",
        help="A native result file or folder. Repeat to combine runs.",
    )
    if task == "scheduling":
        parser.add_argument(
            "--all-runs",
            action="store_true",
            help="Compatibility flag. All distinct run IDs are included.",
        )
    parser.add_argument("--output", default=f"result/{filename}_summary.csv")
    parser.add_argument("--raw-output", default=f"result/{filename}_runs.csv")
    parser.add_argument("--expected-runs", type=int)
    args = parser.parse_args()
    try:
        export(task, args.roots or [default_root], args.output, args.raw_output, args.expected_runs)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(args.output)
    print(args.raw_output)
