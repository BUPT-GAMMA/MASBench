#!/usr/bin/env python3
"""
Analyze a protocol run under a first-answer stopping rule.

Current runs stop at the first valid <A> field. Reuse recorded API counts.
The legacy path also recognizes boxed answers and uses the historical word
counter. Never pool those results with API usage.
"""

from __future__ import annotations

import json
import os
import sys
import argparse
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

# Make `python script/...` work from the repository root.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.conversation import (  # type: ignore  # noqa: E402
    extract_message_block,
    parse_answer,
    ANSWER_TAG_PATTERN,
    BOXED_PATTERN,
)
from src.metrics import count_text_tokens, rescore_run, score_sample, summarize_samples  # noqa: E402


@dataclass
class FirstAnswerSampleStats:
    sample_index: int
    item_id: int | str
    level: str
    ground_truth_answer: str
    first_answer: Optional[str]
    f1_first: float
    f1_team: float
    comm_tokens_first: Optional[int]
    comm_tokens_full: Optional[int]

    @property
    def comm_saving(self) -> Optional[int]:
        if self.comm_tokens_first is None or self.comm_tokens_full is None:
            return None
        return self.comm_tokens_full - self.comm_tokens_first

    @property
    def comm_saving_ratio(self) -> Optional[float]:
        if self.comm_saving is None or not self.comm_tokens_full:
            return None
        return self.comm_saving / float(self.comm_tokens_full)


def strip_answer_spans(text: str) -> str:
    """
    Remove explicit answer spans from visible MESSAGE text.
    """
    text = ANSWER_TAG_PATTERN.sub(" ", text)
    text = BOXED_PATTERN.sub(" ", text)
    return text


def iter_visible_messages(transcript: List[str]) -> List[Tuple[str, str]]:
    """
    Convert transcript turns to (speaker, visible_message).
    """
    visible_turns: List[Tuple[str, str]] = []

    for full in transcript:
        if full.startswith("Alice:"):
            speaker = "Alice"
        elif full.startswith("Bob:"):
            speaker = "Bob"
        else:
            speaker = "UNKNOWN"
            visible_turns.append((speaker, full))
            continue

        message = extract_message_block(full, speaker)
        visible = message
        visible_turns.append((speaker, visible))

    return visible_turns


def compute_first_answer_for_sample(sample: Dict[str, Any]) -> FirstAnswerSampleStats:
    """
    Compute first-answer F1 and communication tokens for one sample.
    """
    gt = sample["ground_truth_answer"]
    comm_tokens_full = sample["comm_tokens"]
    transcript: List[str] = sample["transcript"]
    if "benchmark" in sample:
        # The live adapter stops at the first valid answer. Preserve the
        # recorded API attribution, including null counts and unsent drafts.
        if sample["benchmark"]["condition"]["protocol"] != "message":
            raise ValueError("Expected a protocol run")
        first_answer = sample["final_answer"]
        comm_tokens_first = comm_tokens_full
    else:
        # Historical results had no API journal. Keep this path isolated.
        first_answer = None
        comm_tokens_first = 0
        for _speaker, visible in iter_visible_messages(transcript):
            comm_tokens_first += count_text_tokens(strip_answer_spans(visible))
            first_answer = parse_answer(visible)
            if first_answer:
                break
        if first_answer is None:
            comm_tokens_first = comm_tokens_full
    first = score_sample(
        {
            "ground_truth_answer": gt,
            "final_answer": first_answer,
            "comm_tokens": comm_tokens_first,
        }
    )

    return FirstAnswerSampleStats(
        sample_index=int(sample.get("sample_index", -1)),
        item_id=sample.get("item_id", -1),
        level=str(sample.get("evaluation_group") or sample.get("level", "unknown")),
        ground_truth_answer=gt,
        first_answer=first_answer,
        f1_first=first["f1_team"],
        f1_team=sample["f1_team"],
        comm_tokens_first=comm_tokens_first,
        comm_tokens_full=comm_tokens_full,
    )


def analyze_first_answers(run_summary: Dict[str, Any]) -> Dict[str, Any]:
    """
    Analyze the full protocol result and return aggregate and per-sample stats.
    """
    if (
        "num_samples_completed" in run_summary
        and run_summary.get("num_samples_actual") != run_summary["num_samples_completed"]
    ):
        raise ValueError("Incomplete checkpoint. Resume before analysis.")
    original = rescore_run(run_summary)
    per_sample_stats = [compute_first_answer_for_sample(row) for row in original["samples"]]
    first = summarize_samples(
        [
            {
                "level": row.level,
                "f1_team": row.f1_first,
                "answer_recognized": row.first_answer is not None,
                "comm_tokens": row.comm_tokens_first,
            }
            for row in per_sample_stats
        ]
    )

    return {
        "run_config": {
            "measurement": run_summary.get("measurement", "legacy_words"),
            "dataset_sha256": run_summary.get("dataset_sha256"),
            "dataset_path": run_summary.get("dataset_path"),
            "mode": run_summary.get("mode"),
            "conversation_style": run_summary.get("conversation_style"),
            "num_samples": run_summary.get("num_samples_actual"),
            "model_key": run_summary.get("model_key"),
            "temperature": run_summary.get("temperature"),
            "max_rounds": run_summary.get("max_rounds"),
        },
        "original_metrics": {key: original[key] for key in first},
        "first_answer_metrics": {
            **first,
            "average_f1_first": first["average_f1_team"],
            "average_comm_tokens_first": first["average_comm_tokens"],
            "average_comm_tokens_full": original["average_comm_tokens"],
            "f1_per_1k_tokens_first": first["eff"],
        },
        "per_sample": [asdict(s) for s in per_sample_stats],
    }


def print_report(stats: Dict[str, Any]) -> None:
    """
    Print a compact report.
    """
    run_cfg = stats["run_config"]
    orig = stats["original_metrics"]
    first = stats["first_answer_metrics"]

    def fmt(value: Any, precision: int = 4) -> str:
        if value is None:
            return "---"
        return f"{value:.{precision}f}"

    print("=" * 80)
    print("First-Answer Evaluation (protocol run)")
    print("=" * 80)
    print()
    print("Run config:")
    print(f"  dataset_path      : {run_cfg.get('dataset_path')}")
    print(f"  mode              : {run_cfg.get('mode')}")
    print(f"  conversation_style: {run_cfg.get('conversation_style')}")
    print(f"  num_samples       : {run_cfg.get('num_samples')}")
    print(f"  model_key         : {run_cfg.get('model_key')}")
    print(f"  temperature       : {run_cfg.get('temperature')}")
    print(f"  max_rounds        : {run_cfg.get('max_rounds')}")
    print()

    for label, values in (("Final answer", orig), ("First answer", first)):
        print(label)
        print(f"  Completed: {values['num_samples_completed']}")
        print(f"  Unanswered (F1 = 0): {values['num_unanswered']}")
        print(f"  Mean F1 (0-1): {fmt(values['average_f1_team'])}")
        print(f"  Score (0-100): {fmt(values['score'])}")
        print(f"  Tok: {fmt(values['average_comm_tokens'], 1)}")
        print(f"  Eff: {fmt(values['eff'])}")
    if first["score"] is not None:
        print(f"Score change (first - final): {first['score'] - orig['score']:+.4f}")
    if orig["average_comm_tokens"]:
        ratio = first["average_comm_tokens"] / orig["average_comm_tokens"]
        print(f"Comm token ratio (first/final): {ratio:.3f}")

    print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze first-answer metrics for a protocol experiment result.",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to a protocol result JSON produced by src.run_asymmetric_agents.",
    )
    parser.add_argument(
        "--output",
        default="results/first_answer_eval_protocol.json",
        help="Path for the first-answer analysis JSON output.",
    )
    args = parser.parse_args()

    if os.path.exists(args.output):
        parser.error("Choose a new output path")
    print(f"Loading protocol run results from: {args.input}")
    with open(args.input, "r", encoding="utf-8") as f:
        run_summary = json.load(f)

    stats = analyze_first_answers(run_summary)
    print_report(stats)

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f_out:
        json.dump(stats, f_out, ensure_ascii=False, indent=2)

    print()
    print(f"Detailed results saved to: {args.output}")


if __name__ == "__main__":
    main()
