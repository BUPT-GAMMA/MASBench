#!/usr/bin/env python
# -*- coding: utf-8 -*-


import os
import json
import shutil
import random
import argparse
import sys
from typing import List

DATA_GENERATION_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(DATA_GENERATION_DIR)
for path in (DATA_GENERATION_DIR, PROJECT_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from ground_truth import TaskType
from tagged_data_generator import (
    delete_candidate_solutions,
    generate_ground_truth,
    generate_multiple_tagged_minutes_schedules,
    save_tagged_minutes_schedules,
)


def _minutes_unit_type(x: str) -> int:
    try:
        v = int(x)
    except ValueError:
        raise argparse.ArgumentTypeError('minutes-unit must be an integer')
    if v <= 0:
        raise argparse.ArgumentTypeError('minutes-unit must be a positive integer')
    if 60 % v != 0:
        raise argparse.ArgumentTypeError('minutes-unit must divide 60, e.g. 5/10/12/15/20/30/60')
    return v


def _parse_float_list(csv: str) -> List[float]:
    if not csv:
        return []
    return [float(x.strip()) for x in csv.split(',') if x.strip()]


def _next_numeric_dir(parent: str) -> str:
    os.makedirs(parent, exist_ok=True)
    max_idx = 0
    for name in os.listdir(parent):
        if not name.isdigit():
            continue
        full = os.path.join(parent, name)
        if os.path.isdir(full):
            max_idx = max(max_idx, int(name))
    return os.path.join(parent, str(max_idx + 1))


def generate_one_scenario(args, attempt_index: int) -> tuple[str, int]:
    if args.seed is not None:
        random.seed(args.seed + attempt_index)

    busy_ratios = _parse_float_list(args.busy_ratios) or [0.8, 0.7, 0.6, 0.5]

    results = generate_multiple_tagged_minutes_schedules(
        num_agents=args.num_agents,
        busy_ratios=busy_ratios,
        minutes_unit=args.minutes_unit,
        days=args.days,
        free_ratio_target=args.free_ratio_target,
        free_ratio_other=args.free_ratio_other,
        outlier_prob=args.outlier_prob,
        target_3_tag_prob=args.target_3_tag_prob,
        target_day=args.target_day,
        target_segment=args.target_segment,
    )

    root_dir = args.output_dir or PROJECT_ROOT
    time_unit_dir = f"minutes_{args.minutes_unit}"
    task_type = TaskType.MEETING.value
    base_dir = os.path.join(root_dir, task_type, time_unit_dir, f"{args.days}days", str(args.candidate_num))
    output_dir = _next_numeric_dir(base_dir)

    save_tagged_minutes_schedules(
        results,
        output_dir=output_dir,
        task_type=task_type,
        days=args.days,
        save_excel=not args.no_excel,
    )

    all_plans = generate_ground_truth(
        output_dir=output_dir,
        meeting_duration=args.meeting_duration,
        duty_duration=0,
        task_type=task_type,
        limit_per_type=1_000_000 if args.delete_candidates else 100,
    )

    if args.delete_candidates and all_plans:
        results = delete_candidate_solutions(
            schedules=results,
            all_plans=all_plans,
            target_task_type=task_type,
            candidate_num=args.candidate_num,
            protected_candidate_ratio=args.protected_candidate_ratio,
        )
        save_tagged_minutes_schedules(
            results,
            output_dir=output_dir,
            task_type=task_type,
            days=args.days,
            save_excel=not args.no_excel,
        )
        all_plans = generate_ground_truth(
            output_dir=output_dir,
            meeting_duration=args.meeting_duration,
            duty_duration=0,
            task_type=task_type,
            limit_per_type=1_000_000,
        )

    plans_path = os.path.join(output_dir, "task_plans")
    solutions_count = 0
    if os.path.exists(plans_path):
        try:
            with open(plans_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            entry = data.get(task_type)
            if isinstance(entry, dict):
                solutions = entry.get("solutions") or []
                solutions_count = len(solutions)
        except Exception:
            solutions_count = 0

    return output_dir, solutions_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch minute-resolution meeting generator with agent tags; compatible with tagged_data_generator and adds --target-count"
    )

    parser.add_argument('--days', type=int, default=5, help='Number of days to generate (default: 5)')
    parser.add_argument('--minutes-unit', type=_minutes_unit_type, default=10, help='Minutes per time unit; must divide 60 (default: 10)')
    parser.add_argument('--num-agents', type=int, default=5, help='Number of members (default: 5)')
    parser.add_argument('--busy-ratios', type=str, default='0.85,0.8,0.75', help='Comma-separated candidate busy ratios (default: 0.85,0.8,0.75)')
    parser.add_argument('--free-ratio-target', type=float, default=0.85, help='Fraction of BUSY slots removed within all tag windows (default: 0.85)')
    parser.add_argument('--free-ratio-other', type=float, default=0.45, help='Fraction of BUSY slots removed outside tag windows (default: 0.45)')
    parser.add_argument(
        '--outlier-prob',
        type=float,
        default=0.05,
        help='Probability of a scenario without a shared tag (default: 0.05); each member receives one random tag window, without guaranteed convergence to the target',
    )
    parser.add_argument('--target-3-tag-prob', type=float, default=0.10, help='Probability of generating three tag windows (inlier: one target plus two arbitrary windows; default: 0.10)')
    parser.add_argument('--target-day', type=int, default=None, help='Fix the target intersection day (1..days); random by default')
    parser.add_argument('--target-segment', type=str, default=None, choices=['morning', 'afternoon', 'evening'],
                        help='Fix the target intersection period (morning/afternoon/evening); random by default')
    # Backward-compat (meeting-only now; these are ignored if provided)
    parser.add_argument('--task-type', type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument('--duty-duration', type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument('--meeting-duration', type=int, default=20, help='Meeting duration in minutes (default: 20)')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output root (default: project root); scenarios are stored under meeting/minutes_x/..../candidate_num/1,2,3...')
    parser.add_argument('--delete-candidates', action='store_true', help='Run candidate elimination (disabled by default)')
    parser.add_argument('--candidate-num', type=int, default=2, help='Number of candidates to retain during candidate elimination (default: 2)')
    parser.add_argument('--protected-candidate-ratio', type=float, default=None,
                        help='Prefer this fraction of retained solutions from the candidate group: solutions in the target window for anchored mode, or the chronologically later half for random-tag mode')
    parser.add_argument('--no-excel', action='store_true', help='Skip Excel export; save JSON only')
    parser.add_argument('--seed', type=int, default=None, help='Random seed (unset by default)')

    parser.add_argument('--target-count', type=int, default=50, help='Number of scenarios to retain (default: 50)')

    args = parser.parse_args()
    task_type = TaskType.MEETING.value

    kept = 0
    attempts = 0

    while kept < args.target_count:
        attempts += 1

        output_dir, solutions_count = generate_one_scenario(args, attempts)

        keep = (solutions_count == args.candidate_num) if args.delete_candidates else (solutions_count >= args.candidate_num)
        if keep:
            kept += 1
            print(
                f"[KEEP] {output_dir} ({task_type} solutions={solutions_count}) "
                f"→ kept {kept}/{args.target_count}"
            )
        else:
            reason = (
                f"solutions={solutions_count} != {args.candidate_num}"
                if args.delete_candidates
                else f"solutions={solutions_count} < {args.candidate_num}"
            )
            print(
                f"[DROP] {output_dir} ({task_type} {reason}), deleting.",
            )
            shutil.rmtree(output_dir, ignore_errors=True)

    print(f"Done. Kept {kept} {task_type} scenarios with ≥{args.candidate_num} solutions.")


if __name__ == "__main__":
    main()
