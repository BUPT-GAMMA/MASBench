#!/usr/bin/env python3
"""
Analyze a protocol run under a first-answer stopping rule.

The first answer is the first parseable <A>...</A> or \\boxed{...} answer
inside visible MESSAGE blocks. Communication tokens exclude answer spans and
ignore all turns after the first answer.
"""

from __future__ import annotations

import json
import os
import sys
import types
import argparse
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

# Make `python script/...` work from the repository root.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Avoid requiring the OpenAI package for this offline analysis script.
if "openai" not in sys.modules:
    openai_stub = types.ModuleType("openai")

    class _DummyOpenAI:  # noqa: D401
        """Minimal stub for openai.OpenAI used only to satisfy imports."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:  # pragma: no cover - trivial
            pass

    openai_stub.OpenAI = _DummyOpenAI  # type: ignore[attr-defined]
    sys.modules["openai"] = openai_stub

from src.conversation import (  # type: ignore  # noqa: E402
    extract_message_block,
    parse_answer,
    ANSWER_TAG_PATTERN,
    BOXED_PATTERN,
)
from src.metrics import count_text_tokens, cal_f1_score  # type: ignore  # noqa: E402


@dataclass
class FirstAnswerSampleStats:
    sample_index: int
    item_id: int | str
    level: str
    ground_truth_answer: str
    first_answer: Optional[str]
    f1_first: Optional[float]
    f1_team: Optional[float]
    comm_tokens_first: int
    comm_tokens_full: int

    @property
    def comm_saving(self) -> int:
        return self.comm_tokens_full - self.comm_tokens_first

    @property
    def comm_saving_ratio(self) -> Optional[float]:
        if self.comm_tokens_full <= 0:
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
        visible = message or full
        visible_turns.append((speaker, visible))

    return visible_turns


def compute_first_answer_for_sample(sample: Dict[str, Any]) -> FirstAnswerSampleStats:
    """
    Compute first-answer F1 and communication tokens for one sample.
    """
    gt = sample.get("ground_truth_answer", "")
    f1_team = sample.get("f1_team", None)
    comm_tokens_full = int(sample.get("comm_tokens", 0) or 0)

    transcript: List[str] = sample.get("transcript", [])
    visible_turns = iter_visible_messages(transcript)

    first_answer: Optional[str] = None
    comm_tokens_first = 0

    for _speaker, visible in visible_turns:
        visible_wo_answer = strip_answer_spans(visible)
        comm_tokens_first += count_text_tokens(visible_wo_answer)

        ans = parse_answer(visible)
        if ans is not None:
            first_answer = ans.strip()
            break

    if first_answer is None:
        comm_tokens_first = comm_tokens_full
        f1_first: Optional[float] = None
    else:
        f1_first = cal_f1_score(gt, first_answer)

    return FirstAnswerSampleStats(
        sample_index=int(sample.get("sample_index", -1)),
        item_id=sample.get("item_id", -1),
        level=str(sample.get("level", "unknown")),
        ground_truth_answer=gt,
        first_answer=first_answer,
        f1_first=f1_first,
        f1_team=f1_team,
        comm_tokens_first=comm_tokens_first,
        comm_tokens_full=comm_tokens_full,
    )


def analyze_first_answers(run_summary: Dict[str, Any]) -> Dict[str, Any]:
    """
    Analyze the full protocol result and return aggregate and per-sample stats.
    """
    samples: List[Dict[str, Any]] = run_summary.get("samples", [])

    per_sample_stats: List[FirstAnswerSampleStats] = []
    for sample in samples:
        stats = compute_first_answer_for_sample(sample)
        per_sample_stats.append(stats)

    f1_values = [s.f1_first for s in per_sample_stats if s.f1_first is not None]
    comm_values_first = [s.comm_tokens_first for s in per_sample_stats]
    comm_values_full = [s.comm_tokens_full for s in per_sample_stats]

    avg_f1_first: Optional[float] = (
        sum(f1_values) / len(f1_values) if f1_values else None
    )
    avg_comm_first: Optional[float] = (
        sum(comm_values_first) / len(comm_values_first) if comm_values_first else None
    )
    avg_comm_full: Optional[float] = (
        sum(comm_values_full) / len(comm_values_full) if comm_values_full else None
    )

    total_comm_first = sum(comm_values_first)
    f1_per_1k_first: Optional[float] = None
    if avg_f1_first is not None and total_comm_first > 0:
        f1_per_1k_first = avg_f1_first / (total_comm_first / 1000.0)

    avg_f1_team: Optional[float] = run_summary.get("average_f1_team")
    avg_comm_tokens: Optional[float] = run_summary.get("average_comm_tokens")
    f1_per_1k_original: Optional[float] = run_summary.get("f1_per_1k_tokens")

    return {
        "run_config": {
            "dataset_path": run_summary.get("dataset_path"),
            "mode": run_summary.get("mode"),
            "conversation_style": run_summary.get("conversation_style"),
            "num_samples": run_summary.get("num_samples_actual"),
            "model_key": run_summary.get("model_key"),
            "temperature": run_summary.get("temperature"),
            "max_rounds": run_summary.get("max_rounds"),
        },
        "original_metrics": {
            "average_f1_team": avg_f1_team,
            "average_comm_tokens": avg_comm_tokens,
            "f1_per_1k_tokens": f1_per_1k_original,
        },
        "first_answer_metrics": {
            "average_f1_first": avg_f1_first,
            "average_comm_tokens_first": avg_comm_first,
            "average_comm_tokens_full": avg_comm_full,
            "f1_per_1k_tokens_first": f1_per_1k_first,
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
            return "<n/a>"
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

    print("Original (final-answer + full MESSAGE tokens):")
    print(f"  Average F1 (team best)        : {fmt(orig.get('average_f1_team'))}")
    print(f"  Average comm tokens (shared)  : {fmt(orig.get('average_comm_tokens'), 1)}")
    print(f"  F1 per 1k shared tokens       : {fmt(orig.get('f1_per_1k_tokens'))}")
    print()

    avg_f1_first = first.get("average_f1_first")
    avg_comm_first = first.get("average_comm_tokens_first")
    avg_comm_full = first.get("average_comm_tokens_full")
    f1_per_1k_first = first.get("f1_per_1k_tokens_first")

    print("First-answer scenario (stop at first answer, exclude <A>/\\boxed text):")
    if avg_f1_first is not None:
        print(f"  Average F1 (first answer)     : {avg_f1_first:.4f}")
    else:
        print("  Average F1 (first answer)     : <n/a>")

    if avg_comm_first is not None:
        print(f"  Average comm tokens (first)   : {avg_comm_first:.1f}")
    else:
        print("  Average comm tokens (first)   : <n/a>")

    if avg_comm_full is not None:
        print(f"  Average comm tokens (full)    : {avg_comm_full:.1f}")
    else:
        print("  Average comm tokens (full)    : <n/a>")

    if f1_per_1k_first is not None:
        print(f"  F1 per 1k shared tokens (first): {f1_per_1k_first:.4f}")
    else:
        print("  F1 per 1k shared tokens (first): <n/a>")

    if (
        orig.get("average_f1_team") is not None
        and avg_f1_first is not None
        and orig.get("average_comm_tokens") is not None
        and avg_comm_first is not None
    ):
        delta_f1 = avg_f1_first - orig["average_f1_team"]
        comm_ratio = avg_comm_first / orig["average_comm_tokens"] if orig["average_comm_tokens"] > 0 else None

        print()
        print("Delta vs original:")
        print(f"  ΔF1 (first - final)           : {delta_f1:+.4f}")
        if comm_ratio is not None:
            print(f"  Comm token ratio (first/final): {comm_ratio:.3f}")

    print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze first-answer metrics for a protocol experiment result.",
    )
    parser.add_argument(
        "--input",
        default="results/run_asymmetric_agents_results_gemini_flash_protocol.json",
        help="Path to a protocol result JSON produced by src.run_asymmetric_agents.",
    )
    parser.add_argument(
        "--output",
        default="results/first_answer_eval_protocol.json",
        help="Path for the first-answer analysis JSON output.",
    )
    args = parser.parse_args()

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
