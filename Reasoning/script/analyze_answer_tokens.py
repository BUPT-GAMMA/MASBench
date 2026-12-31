#!/usr/bin/env python3
"""Visible API output on turns that end a dialogue with a valid answer.

This is the entire answer-producing call, including any other generated text.
It is a diagnostic, separate from Tok. An answer string alone has no API usage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation import atomic_json, mean_complete
from src.evaluation.results import read_file, aggregate


def analyze(path):
    rows = read_file(path)
    group = aggregate(rows)
    if group["condition"]["task"] != "reasoning":
        raise ValueError("Expected a Reasoning result")
    answers = []
    for row in rows:
        if not row["metadata"]["answer_recognized"]:
            continue
        calls = row["usage"]["calls"]
        if not calls or calls[-1]["stage"] != "message" or calls[-1]["status"] != "ok":
            raise ValueError("Answer without a final model turn")
        call = calls[-1]
        answers.append(
            dict(
                instance=row["instance_id"],
                run=row["run_id"],
                item_id=row["metadata"]["item_id"],
                actor=call["actor"],
                turn=call["turn"],
                call_id=call["call_id"],
                visible=call["counts"]["visible"],
                output=call["counts"]["output"],
            )
        )
    return dict(
        scope="answer_producing_calls",
        runs=len(rows),
        answered=len(answers),
        mean_visible=mean_complete(r["visible"] for r in answers),
        mean_output=mean_complete(r["output"] for r in answers),
        calls=answers,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Native JSON result")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        summary = analyze(args.input)
        if args.output:
            if args.output.exists():
                parser.error("Choose a new output path")
            atomic_json(args.output, summary)
        print(json.dumps({k: v for k, v in summary.items() if k != "calls"}, indent=2))
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
