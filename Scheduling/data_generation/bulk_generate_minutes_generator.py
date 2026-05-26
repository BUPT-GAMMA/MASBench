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
        raise argparse.ArgumentTypeError('minutes-unit 必须为整数')
    if v <= 0:
        raise argparse.ArgumentTypeError('minutes-unit 必须为正整数')
    if 60 % v != 0:
        raise argparse.ArgumentTypeError('minutes-unit 必须是 60 的约数，例如 5/10/12/15/20/30/60')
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
        description="批量分钟粒度（Agent Tag）meeting 生成器，参数与 tagged_data_generator 兼容，额外支持 --target-count"
    )

    parser.add_argument('--days', type=int, default=5, help='生成天数（默认 5）')
    parser.add_argument('--minutes-unit', type=_minutes_unit_type, default=10, help='分钟粒度（每单位分钟），须为 60 的约数（默认 10）')
    parser.add_argument('--num-agents', type=int, default=5, help='成员数量（默认 5）')
    parser.add_argument('--busy-ratios', type=str, default='0.85,0.8,0.75', help='忙碌比例候选列表，逗号分隔（默认 0.85,0.8,0.75）')
    parser.add_argument('--free-ratio-target', type=float, default=0.85, help='在所有 Tag windows 内删除 BUSY 的比例（默认 0.85）')
    parser.add_argument('--free-ratio-other', type=float, default=0.45, help='在 Tag windows 之外删除 BUSY 的比例（默认 0.25）')
    parser.add_argument(
        '--outlier-prob',
        type=float,
        default=0.05,
        help='随机生成“不采用公共 tag”的场景概率（默认 0.05）；触发时每个成员只分配 1 个随机 tag window（此时不保证收敛到 target）',
    )
    parser.add_argument('--target-3-tag-prob', type=float, default=0.10, help='生成 3 个 tag window 的概率（inlier: 1个目标+2个任意；默认 0.10）')
    parser.add_argument('--target-day', type=int, default=None, help='固定目标交集的 Day（1..days），默认随机')
    parser.add_argument('--target-segment', type=str, default=None, choices=['morning', 'afternoon', 'evening'],
                        help='固定目标交集的时间段（morning/afternoon/evening），默认随机')
    # Backward-compat (meeting-only now; these are ignored if provided)
    parser.add_argument('--task-type', type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument('--duty-duration', type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument('--meeting-duration', type=int, default=20, help='会议任务时长（分钟，默认 20）')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='输出根目录（默认项目根目录；真实场景目录为 meeting/minutes_x/..../candidate_num/1,2,3...）')
    parser.add_argument('--delete-candidates', action='store_true', help='执行“候选解消解”步骤（默认不执行）')
    parser.add_argument('--candidate-num', type=int, default=2, help='保留的候选解数量（仅在执行“候选解消解”步骤时有效，默认 2）')
    parser.add_argument('--protected-candidate-ratio', type=float, default=None,
                        help='若指定，则保留的解会按该比例优先从“候选组”里选；anchored 模式候选组=落在目标窗口内的解；random-tag 模式候选组=按时间排序的后一半解')
    parser.add_argument('--no-excel', action='store_true', help='不导出 Excel（仅保存 JSON）')
    parser.add_argument('--seed', type=int, default=None, help='随机种子（默认无）')

    parser.add_argument('--target-count', type=int, default=50, help='最终保留的场景数量（默认 50）')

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
