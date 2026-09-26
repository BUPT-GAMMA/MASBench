#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Minute-level schedule data generator with "Agent Tags".

Key differences:
1) Assign each agent an availability "Agent Tag" (e.g. "Day 5 afternoon + Day 3 morning", "Day 2 all day").
2) Turn tags into free time slots by removing BUSY activities (inside Tag windows and optionally outside).
3) Target Intersection: each run randomly anchors a shared target window (Day N + segment).
   - With probability (1 - outlier_prob): use the target window as the ONLY common tag across agents (anchored mode).
   - With probability (outlier_prob): do NOT enforce any shared tag; each agent gets ONE random tag (random-tag mode).
   In random-tag mode, convergence is not expected; if `--protected-candidate-ratio` is set, it biases protected plans
   toward the latter half of plans (by time) instead of the target window.
"""

import argparse
import glob
import json
import os
import random
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

DATA_GENERATION_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(DATA_GENERATION_DIR)
for path in (DATA_GENERATION_DIR, PROJECT_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

try:
    from schedule import Schedule
    from schedule_generator import create_schedule_generator
    from activity import ActivityType
    from ground_truth import GroundTruth, TaskType, TaskPlan
except ModuleNotFoundError as e:
    missing = getattr(e, "name", None) or str(e)
    raise SystemExit(
        f"Missing dependency: {missing}\n"
        "Please install at least: pandas numpy openpyxl\n"
        "Example: pip install pandas numpy openpyxl\n"
    )


SEGMENT_RANGES_HOURS: Dict[str, Tuple[int, int]] = {
    "morning": (8, 12),
    "afternoon": (14, 18),
    "evening": (20, 22),
}

SEGMENT_NAMES = {k: k for k in SEGMENT_RANGES_HOURS.keys()}


@dataclass(frozen=True)
class AvailabilityWindow:
    """An availability window defined by (day index) + hour range."""

    day: int  # 1-based, within [1, days]
    start_hour: int  # [0, 24)
    end_hour: int  # (0, 24]
    label: str
    is_target: bool = False


class TaggedMinutesResult:
    """Generation result for one agent."""

    def __init__(
        self,
        original_schedule: Schedule,
        final_schedule: Schedule,
        target_window: AvailabilityWindow,
        agent_tag: Dict,
        busy_ratio: float,
        free_ratio_target: float,
        free_ratio_other: float,
        tag_mode: str | None = None,
    ):
        self.original_schedule = original_schedule
        self.final_schedule = final_schedule
        self.target_window = target_window
        self.agent_tag = agent_tag
        self.busy_ratio = busy_ratio
        self.free_ratio_target = free_ratio_target
        self.free_ratio_other = free_ratio_other
        self.tag_mode = tag_mode
        self.member_id = original_schedule.member_id
        self.member_name = original_schedule.member_name


def _minutes_unit_type(x: str) -> int:
    try:
        v = int(x)
    except ValueError:
        raise argparse.ArgumentTypeError("minutes-unit must be an integer")
    if v <= 0:
        raise argparse.ArgumentTypeError("minutes-unit must be a positive integer")
    if 60 % v != 0:
        raise argparse.ArgumentTypeError("minutes-unit must divide 60, e.g. 5/10/12/15/20/30/60")
    return v


def _parse_float_list(csv: str) -> List[float]:
    if not csv:
        return []
    return [float(x.strip()) for x in csv.split(",") if x.strip()]


def _time_factor_from_schedule(schedule: Schedule) -> int:
    if schedule.time_unit == "hours":
        return 1
    if isinstance(schedule.time_unit, str) and schedule.time_unit.startswith("minutes_"):
        mu = int(schedule.time_unit.split("_")[1])
        if mu <= 0 or 60 % mu != 0:
            raise ValueError(f"minutes unit must divide 60, got: {mu}")
        return 60 // mu
    raise ValueError(f"Unsupported time_unit: {schedule.time_unit}")


def _is_busy_activity(activity: Dict) -> bool:
    at = activity.get("activity_type")
    if hasattr(at, "value"):
        at = at.value
    return "BUSY" in str(at)


def _compute_busy_ratio(schedule: Schedule, total_slots: int) -> float:
    if total_slots <= 0:
        return 0.0
    busy_units = 0
    for act in schedule.activities:
        if _is_busy_activity(act):
            busy_units += int(act["end_time"]) - int(act["start_time"])
    return busy_units / total_slots


def _expand_windows_to_ranges(schedule: Schedule, windows: List[AvailabilityWindow]) -> List[Tuple[int, int, bool, str]]:
    factor = _time_factor_from_schedule(schedule)
    units_per_day = 24 * factor
    total_units = schedule.end_time - schedule.start_time
    if total_units <= 0:
        return []
    total_days = total_units // units_per_day
    if total_days <= 0:
        return []

    ranges: List[Tuple[int, int, bool, str]] = []
    for w in windows:
        if w.day <= 0 or w.day > total_days:
            continue
        if not (0 <= w.start_hour < 24 and 0 < w.end_hour <= 24 and w.start_hour < w.end_hour):
            continue

        day_idx0 = w.day - 1
        start = schedule.start_time + day_idx0 * units_per_day + w.start_hour * factor
        end = schedule.start_time + day_idx0 * units_per_day + w.end_hour * factor
        start = max(start, schedule.start_time)
        end = min(end, schedule.end_time)
        if start < end:
            ranges.append((start, end, w.is_target, w.label))
    return ranges


def _available_days(days: int) -> List[int]:
    if days <= 0:
        return []
    return list(range(1, days + 1))


def _choose_target_window(
    days: int,
    target_day: int | None = None,
    target_segment: str | None = None,
) -> AvailabilityWindow:
    """
    Choose a target intersection window (Day N + segment).
    - day: 1..days
    - segment: morning(8-12) / afternoon(14-18) / evening(20-22)
    """
    available = _available_days(days)
    if not available:
        raise ValueError("days must be a positive integer")

    if target_day is None:
        day = random.choice(available)
    else:
        if target_day not in available:
            raise ValueError(f"target-day={target_day} must be within [1, {days}]")
        day = target_day

    if target_segment is None:
        segment = random.choice(list(SEGMENT_RANGES_HOURS.keys()))
    else:
        segment = target_segment.strip().lower()
        if segment not in SEGMENT_RANGES_HOURS:
            raise ValueError(f"target-segment must be one of {list(SEGMENT_RANGES_HOURS.keys())}")

    sh, eh = SEGMENT_RANGES_HOURS[segment]
    label = f"Day {day} {SEGMENT_NAMES.get(segment, segment)}"
    return AvailabilityWindow(day=day, start_hour=sh, end_hour=eh, label=label, is_target=True)


def _segment_from_window(window: AvailabilityWindow) -> str:
    if (window.start_hour, window.end_hour) == SEGMENT_RANGES_HOURS["morning"]:
        return "morning"
    if (window.start_hour, window.end_hour) == SEGMENT_RANGES_HOURS["afternoon"]:
        return "afternoon"
    if (window.start_hour, window.end_hour) == SEGMENT_RANGES_HOURS["evening"]:
        return "evening"
    return "custom"


def delete_candidate_solutions(
    schedules: List[TaggedMinutesResult],
    all_plans: Dict[str, List[TaskPlan]],
    target_task_type: str,
    candidate_num: int = 2,
    protected_candidate_ratio: float | None = None,
) -> List[TaggedMinutesResult]:
    """
    Reduce candidate solutions so the generated scenario has a controlled number
    of feasible plans.

    High level:
    - Pick `candidate_num` plans to protect (random by default; optionally biased).
    - For every other plan, insert a 1-slot BUSY block for some member at some time,
      chosen to minimize harm to protected plans and maximize harm to other deletions.
    """
    if candidate_num <= 0:
        return schedules
    if protected_candidate_ratio is not None and (protected_candidate_ratio < 0 or protected_candidate_ratio > 1):
        raise ValueError("protected_candidate_ratio must be in [0, 1] or None (fully random)")
    if not schedules:
        return schedules

    schedules.sort(key=lambda x: len(x.final_schedule.activities))

    for s in schedules:
        sched = s.final_schedule
        sched.time_slots = [0] * (sched.end_time - sched.start_time)
        for activity in sched.activities:
            start_time = activity["start_time"]
            end_time = activity["end_time"]
            for t in range(start_time, end_time):
                if 0 <= t < len(sched.time_slots):
                    sched.time_slots[t] += 1

    def _meeting_harm_score(
        t: int,
        member_id: int,
        delete_plan: TaskPlan,
        protected_plans: List[TaskPlan],
        delete_plans: List[TaskPlan],
        time_slots: List[int],
    ) -> Tuple[int, int, int]:
        protected_harm = 0
        for pp in protected_plans:
            if pp.start_time <= t < pp.end_time:
                assigned = pp.assignments.get(t, []) if pp.assignments else []
                if member_id in assigned:
                    protected_harm += 1

        global_harm = 0
        for op in delete_plans:
            if op.start_time <= t < op.end_time:
                assigned = op.assignments.get(t, []) if op.assignments else []
                if member_id in assigned:
                    global_harm += 1

        start = delete_plan.start_time
        for i in range(delete_plan.start_time, 0, -1):
            if time_slots[i] == 0:
                start = i
            else:
                break

        end = delete_plan.end_time
        for i in range(delete_plan.end_time - 1, len(time_slots), 1):
            if time_slots[i] == 0:
                end = i
            else:
                break

        min_distance = min(t - start, end - t)
        return (protected_harm, -global_harm, min_distance)

    def _min_distince_from_edge(
        start: int,
        end: int,
        schedule: Schedule,
        protected_intervals: List[Tuple[int, int]] | None = None,
        date: int | None = None,
    ) -> int:
        protected_intervals = protected_intervals or []
        if date is None:
            return -1

        range_start = start + date * schedule._unit_per_day()
        range_end = end + date * schedule._unit_per_day()
        time_slots = schedule.time_slots

        for i in range(range_start, 0, -1):
            if time_slots[i] == 0:
                start = i
            else:
                break

        for i in range(range_end - 1, len(time_slots), 1):
            if time_slots[i] == 0:
                end = i
            else:
                break

        min_t = -1
        min_distance = 999
        for i, t in enumerate(range(range_start, range_end)):
            blocked = False
            for p in protected_intervals:
                if p[0] <= start + i < p[1]:
                    blocked = True
                    break
            if blocked:
                continue
            distance = min(t - range_start, range_end - t)
            if distance < min_distance:
                min_distance = distance
                min_t = t
        return min_t

    def _insert_min_unit_block(member_id: int, t: int, duration: int = 1, schedules_: List[TaggedMinutesResult] | None = None):
        if schedules_ is None:
            return
        target_sched = None
        index = -1
        for i, s in enumerate(schedules_):
            if s.final_schedule.member_id == member_id:
                target_sched = s.final_schedule
                index = i
                break
        if target_sched is None or index == -1:
            return

        if t < 0 or t + duration > target_sched.end_time:
            return
        if t >= len(target_sched.time_slots):
            return
        if target_sched.time_slots[t] != 0:
            return

        upd = target_sched._unit_per_day()
        date = ((t - target_sched.start_time) // upd) + 1

        new_activity = {
            "date": date,
            "start_time": t,
            "end_time": t + duration,
            "activity_type": ActivityType.BUSY,
            "activity_id": random.randint(1, 1000000),
            "week_id": (date - 1) // getattr(target_sched, "week_day", 7) + 1 if getattr(target_sched, "week_day", 7) else 1,
            "description": f"Busy: {random.choice(['work', 'study', 'meeting', 'exercise', 'shopping', 'reading', 'watch movie', 'do housework'])}",
        }

        schedules_[index].final_schedule.activities.append(new_activity)
        schedules_[index].final_schedule.time_slots[t] += 1

    def _round_half_up(x: float) -> int:
        if x <= 0:
            return 0
        return int(x + 0.5)

    def _select_protected_plans(
        all_plans_: List[TaskPlan],
        candidate_plans_: List[TaskPlan],
        candidate_num_: int,
        ratio_: float,
    ) -> List[TaskPlan]:
        if candidate_num_ <= 0 or not all_plans_:
            return []
        if candidate_num_ >= len(all_plans_):
            return list(all_plans_)

        candidate_set = set(candidate_plans_)
        other_plans_ = [p for p in all_plans_ if p not in candidate_set]

        desired_from_candidate = _round_half_up(candidate_num_ * ratio_)
        selected: List[TaskPlan] = []

        take_candidate = min(len(candidate_plans_), desired_from_candidate)
        if take_candidate > 0:
            selected.extend(random.sample(candidate_plans_, take_candidate))

        remaining = candidate_num_ - len(selected)
        take_other = min(len(other_plans_), remaining)
        if take_other > 0:
            selected.extend(random.sample(other_plans_, take_other))

        remaining = candidate_num_ - len(selected)
        if remaining > 0:
            leftovers = [p for p in all_plans_ if p not in set(selected)]
            if leftovers:
                selected.extend(random.sample(leftovers, min(len(leftovers), remaining)))

        return selected

    if target_task_type == TaskType.MEETING.value:
        plans = all_plans.get(TaskType.MEETING.value, [])
        if len(plans) <= candidate_num:
            return schedules

        if protected_candidate_ratio is None:
            selected_plans = random.sample(plans, candidate_num)
        else:
            tag_mode = getattr(schedules[0], "tag_mode", None)
            if tag_mode == "random_single_tag":
                # Random-tag mode: there is no meaningful target window to bias toward.
                # Instead, bias by time: sort plans, take ~ratio from the latter half, rest from the former half.
                sorted_plans = sorted(plans, key=lambda p: (int(p.start_time), int(p.end_time)))
                mid = len(sorted_plans) // 2
                first_half = sorted_plans[:mid]
                second_half = sorted_plans[mid:]
                selected_plans = _select_protected_plans(
                    all_plans_=sorted_plans,
                    candidate_plans_=second_half,
                    candidate_num_=candidate_num,
                    ratio_=protected_candidate_ratio,
                )
            else:
                # Anchored mode: bias toward solutions inside the target window.
                target_window = schedules[0].target_window
                target_ranges = _expand_windows_to_ranges(schedules[0].final_schedule, [target_window])
                candidate_plans = [
                    p
                    for p in plans
                    if any((p.start_time >= rs and p.end_time <= re) for rs, re, _is_target, _label in target_ranges)
                ]
                selected_plans = _select_protected_plans(
                    all_plans_=plans,
                    candidate_plans_=candidate_plans,
                    candidate_num_=candidate_num,
                    ratio_=protected_candidate_ratio,
                )

        protected_set = set(selected_plans)
        valid_plans = set(plans)

        def _pick_any_free_member_id(t: int) -> int | None:
            for s in schedules:
                if 0 <= t < len(s.final_schedule.time_slots) and s.final_schedule.time_slots[t] == 0:
                    return s.final_schedule.member_id
            return None

        while len(valid_plans) > candidate_num:
            remaining_to_remove = len(valid_plans) - candidate_num
            protected_valid = valid_plans & protected_set

            coverage: Dict[int, List[int]] = {}  # t -> [total, protected]
            for p in valid_plans:
                for t in range(p.start_time, p.end_time):
                    entry = coverage.get(t)
                    if entry is None:
                        entry = [0, 0]
                        coverage[t] = entry
                    entry[0] += 1
                    if p in protected_valid:
                        entry[1] += 1

            best_choice = None  # (score_tuple, t, member_id, remove_count)
            def _pick_best_choice(*, allow_protected_only: bool) -> tuple | None:
                best = None
                for t, (total_cnt, protected_cnt) in coverage.items():
                    unprotected_cnt = total_cnt - protected_cnt
                    if not allow_protected_only and unprotected_cnt <= 0:
                        continue
                    if total_cnt > remaining_to_remove:
                        continue
                    member_id = _pick_any_free_member_id(t)
                    if member_id is None:
                        continue

                    score = (protected_cnt, remaining_to_remove - total_cnt, -total_cnt)
                    if best is None or score < best[0]:
                        best = (score, t, member_id, total_cnt)
                return best

            best_choice = _pick_best_choice(allow_protected_only=False)
            if best_choice is None:
                best_choice = _pick_best_choice(allow_protected_only=True)

            if best_choice is None:
                break

            _score, best_t, target_member_id, _remove_cnt = best_choice
            _insert_min_unit_block(target_member_id, best_t, duration=1, schedules_=schedules)

            invalidated = {p for p in valid_plans if p.start_time <= best_t < p.end_time}
            valid_plans.difference_update(invalidated)

        return schedules

    if target_task_type == TaskType.COLLABORATIVE_DUTY.value:
        plans = all_plans.get(TaskType.COLLABORATIVE_DUTY.value, [])
        if len(plans) <= candidate_num:
            return schedules

        if protected_candidate_ratio is None:
            selected_plans = random.sample(plans, candidate_num)
        else:
            target_window = schedules[0].target_window
            time_unit = schedules[0].final_schedule.time_unit
            factor = 1
            if isinstance(time_unit, str) and time_unit.startswith("minutes_"):
                factor = 60 // int(time_unit.split("_")[1])
            target_start = target_window.start_hour * factor
            target_end = target_window.end_hour * factor
            candidate_plans = [p for p in plans if p.start_time >= target_start and p.end_time <= target_end]
            selected_plans = _select_protected_plans(
                all_plans_=plans,
                candidate_plans_=candidate_plans,
                candidate_num_=candidate_num,
                ratio_=protected_candidate_ratio,
            )
        protected_set = set(selected_plans)

        # Build an incremental (monotonic) view of "who is still available" per plan per day.
        # This lets us estimate how many plans each BUSY insertion would invalidate, and avoid
        # deleting too many solutions (never go below candidate_num).
        plan_day_members: Dict[TaskPlan, Dict[int, set[int]]] = {}
        for p in plans:
            day_map: Dict[int, set[int]] = {}
            for day_key, member_ids in (p.assignments or {}).items():
                try:
                    day_idx = int(day_key)
                except Exception:
                    continue
                member_set: set[int] = set()
                for mid in member_ids or []:
                    try:
                        member_set.add(int(mid))
                    except Exception:
                        continue
                day_map[day_idx] = member_set
            plan_day_members[p] = day_map

        member_schedules: Dict[int, Schedule] = {int(s.final_schedule.member_id): s.final_schedule for s in schedules}
        units_per_day = schedules[0].final_schedule._unit_per_day()

        def _can_insert(member_id: int, abs_t: int) -> bool:
            sched = member_schedules.get(int(member_id))
            if sched is None:
                return False
            if abs_t < 0 or abs_t >= len(sched.time_slots):
                return False
            return sched.time_slots[abs_t] == 0

        valid_plans = set(plans)

        # Greedy reduction: each insertion invalidates <= remaining_to_remove plans.
        while len(valid_plans) > candidate_num:
            remaining_to_remove = len(valid_plans) - candidate_num
            delete_candidates = list(valid_plans - protected_set)
            if not delete_candidates:
                break

            best_choice = None  # (score_tuple, day_idx, within_t, member_id)

            for p in delete_candidates:
                day_map = plan_day_members.get(p, {})
                if not day_map:
                    continue

                within_candidates = [p.start_time, p.end_time - 1]
                mid = (p.start_time + p.end_time) // 2
                if p.start_time <= mid < p.end_time:
                    within_candidates.append(mid)

                for day_idx, member_set in day_map.items():
                    if not member_set:
                        continue

                    for within_t in within_candidates:
                        if not (p.start_time <= within_t < p.end_time):
                            continue
                        abs_t = within_t + int(day_idx) * units_per_day

                        for member_id in member_set:
                            if not _can_insert(int(member_id), abs_t):
                                continue

                            invalidated: List[TaskPlan] = []
                            touched_protected = 0
                            for q in valid_plans:
                                if not (q.start_time <= within_t < q.end_time):
                                    continue
                                q_day_map = plan_day_members.get(q, {})
                                q_set = q_day_map.get(int(day_idx))
                                if not q_set or int(member_id) not in q_set:
                                    continue
                                if q in protected_set:
                                    touched_protected += 1
                                if len(q_set) == 1:
                                    invalidated.append(q)

                            invalid_total = len(invalidated)
                            if invalid_total <= 0:
                                continue
                            if invalid_total > remaining_to_remove:
                                continue

                            invalid_protected = sum(1 for q in invalidated if q in protected_set)
                            invalid_unprotected = invalid_total - invalid_protected
                            if invalid_unprotected <= 0:
                                continue

                            # Prefer not to invalidate protected plans; then minimize touching them;
                            # then delete as many as possible without overshoot.
                            score = (
                                invalid_protected,
                                touched_protected,
                                remaining_to_remove - invalid_total,
                                -invalid_total,
                            )
                            if best_choice is None or score < best_choice[0]:
                                best_choice = (score, int(day_idx), int(within_t), int(member_id))

            if best_choice is None:
                # No safe single-slot insertion can reduce solutions without overshoot.
                break

            _score, best_day, best_within, best_member = best_choice
            best_abs_t = best_within + best_day * units_per_day
            _insert_min_unit_block(best_member, best_abs_t, duration=1, schedules_=schedules)

            # Update availability sets and remove any plans that become impossible.
            newly_invalidated: set[TaskPlan] = set()
            for q in list(valid_plans):
                if not (q.start_time <= best_within < q.end_time):
                    continue
                q_day_map = plan_day_members.get(q, {})
                q_set = q_day_map.get(best_day)
                if not q_set or best_member not in q_set:
                    continue
                q_set.discard(best_member)
                if not q_set:
                    newly_invalidated.add(q)
            valid_plans.difference_update(newly_invalidated)

        return schedules

    return schedules


def _remove_busy_activities_in_ranges(
    schedule: Schedule,
    ranges: List[Tuple[int, int, bool, str]],
    free_ratio_target: float,
    free_ratio_other: float,
) -> int:
    removed = 0
    for start, end, is_target, _label in ranges:
        ratio = free_ratio_target if is_target else free_ratio_other
        if ratio <= 0:
            continue

        activities_in_range = schedule.get_activities_in_time_range(start, end)
        busy_acts = [a for a in activities_in_range if _is_busy_activity(a)]
        if not busy_acts:
            continue

        if ratio >= 1.0:
            to_remove = busy_acts
        else:
            num_to_remove = int(len(busy_acts) * ratio)
            if num_to_remove <= 0:
                continue
            to_remove = random.sample(busy_acts, num_to_remove)

        for act in to_remove:
            if act in schedule.activities:
                schedule.activities.remove(act)
                removed += 1
    return removed


def _merge_time_ranges(ranges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    cleaned = [(int(s), int(e)) for s, e in ranges if s is not None and e is not None and int(s) < int(e)]
    if not cleaned:
        return []
    cleaned.sort(key=lambda x: (x[0], x[1]))
    merged: List[Tuple[int, int]] = []
    cur_s, cur_e = cleaned[0]
    for s, e in cleaned[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
            continue
        merged.append((cur_s, cur_e))
        cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))
    return merged


def _overlaps_any(start: int, end: int, merged_ranges: List[Tuple[int, int]]) -> bool:
    if start >= end:
        return False
    for s, e in merged_ranges:
        if e <= start:
            continue
        if s >= end:
            return False
        return True
    return False


def _remove_busy_activities_by_tag_and_outside(
    schedule: Schedule,
    tag_ranges: List[Tuple[int, int]],
    free_ratio_in_tag: float,
    free_ratio_outside: float,
) -> int:
    """
    Remove BUSY activities to create free slots.

    New semantics:
    - Inside ANY tag window: delete BUSY with probability/ratio `free_ratio_in_tag` (CLI: --free-ratio-target).
    - Outside ALL tag windows: delete BUSY with probability/ratio `free_ratio_outside` (CLI: --free-ratio-other).
    """
    merged = _merge_time_ranges(tag_ranges)

    busy_in_tag: List[Dict] = []
    busy_outside: List[Dict] = []
    for act in list(schedule.activities):
        if not _is_busy_activity(act):
            continue
        try:
            start = int(act.get("start_time"))
            end = int(act.get("end_time"))
        except Exception:
            continue
        if _overlaps_any(start, end, merged):
            busy_in_tag.append(act)
        else:
            busy_outside.append(act)

    def _pick_to_remove(busy_list: List[Dict], ratio: float) -> List[Dict]:
        if ratio <= 0 or not busy_list:
            return []
        if ratio >= 1.0:
            return list(busy_list)
        num_to_remove = int(len(busy_list) * ratio)
        if num_to_remove <= 0:
            return []
        return random.sample(busy_list, num_to_remove)

    to_remove = []
    to_remove.extend(_pick_to_remove(busy_in_tag, free_ratio_in_tag))
    to_remove.extend(_pick_to_remove(busy_outside, free_ratio_outside))

    removed = 0
    for act in to_remove:
        if act in schedule.activities:
            schedule.activities.remove(act)
            removed += 1
    return removed


def _window_label(day: int, segment: str) -> str:
    return f"Day {day} {SEGMENT_NAMES.get(segment, segment)}"


def _build_standard_window(day: int, segment: str, *, is_target: bool) -> AvailabilityWindow:
    if segment not in SEGMENT_RANGES_HOURS:
        raise ValueError(f"Unknown segment: {segment}")
    sh, eh = SEGMENT_RANGES_HOURS[segment]
    return AvailabilityWindow(day=day, start_hour=sh, end_hour=eh, label=_window_label(day, segment), is_target=is_target)


def _build_agent_tag_from_windows(windows: List[AvailabilityWindow]) -> Dict:
    if not windows:
        return {"name": "", "includes_target": False, "windows": []}

    ordered = sorted(windows, key=lambda w: (int(w.day), int(w.start_hour), int(w.end_hour), str(w.label)))

    unique_days = {w.day for w in ordered}
    hour_pairs = {(w.start_hour, w.end_hour) for w in ordered}
    is_all_day = (
        len(unique_days) == 1
        and len(ordered) == len(SEGMENT_RANGES_HOURS)
        and hour_pairs == set(SEGMENT_RANGES_HOURS.values())
    )
    if is_all_day:
        day = ordered[0].day
        name = f"Day {day} all day"
    else:
        name = " + ".join(w.label for w in ordered)

    return {
        "name": name,
        "includes_target": any(bool(w.is_target) for w in ordered),
        "windows": [w.__dict__ for w in ordered],
    }


def _assign_agent_tag_windows(
    *,
    num_agents: int,
    days: int,
    target_window: AvailabilityWindow,
    target_3_tag_prob: float,
    tags_per_agent: Tuple[int, int] = (2, 3),
    max_attempts: int = 200,
) -> List[List[AvailabilityWindow]]:
    """
    Assign 2–3 standard windows to each agent.

    Semantics:
    - Every agent includes `target_window`.
    - Enforce: the target window is the ONLY window shared by all agents.
    - `target_3_tag_prob` controls the probability of getting 3 windows (otherwise 2):
        - 1 target + (total-1) random non-target windows
    """
    if num_agents <= 0:
        return []
    if days <= 0:
        raise ValueError("days must be a positive integer")
    if not (0.0 <= target_3_tag_prob < 1.0):
        raise ValueError("target_3_tag_prob must be in [0, 1)")

    min_tags, max_tags = tags_per_agent
    if min_tags < 1 or max_tags < min_tags:
        raise ValueError("tags_per_agent must be a valid (min, max) tuple")
    if min_tags > 3 or max_tags > 3:
        raise ValueError("This generator only supports up to 3 tags per agent (morning/afternoon/evening)")

    segments = list(SEGMENT_RANGES_HOURS.keys())
    target_segment = _segment_from_window(target_window)
    if target_segment not in SEGMENT_RANGES_HOURS:
        raise ValueError("target_window must be one of the standard segments")

    target_key = (int(target_window.day), str(target_segment))
    all_keys = [(int(d), str(seg)) for d in range(1, days + 1) for seg in segments]
    non_target_keys = [k for k in all_keys if k != target_key]
    if not non_target_keys:
        raise ValueError("No non-target windows available; increase days or segments")

    def _pick_total_windows() -> int:
        if min_tags == max_tags:
            return min_tags
        total = 3 if (max_tags >= 3 and random.random() < target_3_tag_prob) else 2
        return max(min_tags, min(max_tags, total))

    for _attempt in range(max_attempts):
        inlier_indices = list(range(num_agents))
        num_inliers = len(inlier_indices)

        desired_totals = [_pick_total_windows() for _ in range(num_agents)]

        agent_keys: List[set[tuple[int, str]]] = [set() for _ in range(num_agents)]
        for i in inlier_indices:
            agent_keys[i].add(target_key)

        inlier_counts: Dict[tuple[int, str], int] = {k: 0 for k in non_target_keys}

        def _has_target_day_extra(agent_idx: int) -> bool:
            for d, seg in agent_keys[agent_idx]:
                if d == target_key[0] and seg != target_key[1]:
                    return True
            return False

        def _can_add_inlier(agent_idx: int, key: tuple[int, str]) -> bool:
            if key == target_key:
                return False
            if key in agent_keys[agent_idx]:
                return False
            # Avoid accidentally creating "target day all day" tags:
            # inliers may take at most 1 extra window on the target day.
            if key[0] == target_key[0] and key[1] != target_key[1] and _has_target_day_extra(agent_idx):
                return False
            if num_inliers <= 1:
                return True
            # If a key is already used by (num_inliers-1) inliers, adding it to the last inlier would make it common.
            return inlier_counts.get(key, 0) <= num_inliers - 2

        ok = True

        # 1) Assign extras for inliers with global constraint (only target is common among inliers)
        for i in inlier_indices:
            extras_needed = max(0, desired_totals[i] - 1)
            for _ in range(extras_needed):
                candidates = [k for k in non_target_keys if _can_add_inlier(i, k)]
                if not candidates:
                    ok = False
                    break
                min_count = min(inlier_counts.get(k, 0) for k in candidates)
                low = [k for k in candidates if inlier_counts.get(k, 0) == min_count]
                k = random.choice(low)
                agent_keys[i].add(k)
                inlier_counts[k] = inlier_counts.get(k, 0) + 1
            if not ok:
                break

        if not ok:
            continue

        if num_inliers > 1 and any(c >= num_inliers for c in inlier_counts.values()):
            continue

        # Build AvailabilityWindow objects per agent
        per_agent_windows: List[List[AvailabilityWindow]] = []
        for i in range(num_agents):
            windows: List[AvailabilityWindow] = []
            for d, seg in sorted(agent_keys[i], key=lambda x: (x[0], x[1])):
                if (d, seg) == target_key:
                    windows.append(target_window)
                else:
                    windows.append(_build_standard_window(day=int(d), segment=str(seg), is_target=False))
            per_agent_windows.append(windows)

        return per_agent_windows

    raise RuntimeError(
        "Failed to assign agent tags under constraints; try reducing --num-agents or --target-3-tag-prob, or increase --days"
    )


def _sample_agent_availability_tag(
    target: AvailabilityWindow,
    available_days: List[int],
    outlier_prob: float = 0.02,
    target_3_tag_prob: float = 0.10,
) -> Dict:
    if not (0.0 <= outlier_prob < 1.0):
        raise ValueError("outlier_prob must be in [0, 1)")
    if not (0.0 <= target_3_tag_prob < 1.0):
        raise ValueError("target_3_tag_prob must be in [0, 1)")

    segments = list(SEGMENT_RANGES_HOURS.keys())
    target_segment = _segment_from_window(target)
    if target_segment not in SEGMENT_RANGES_HOURS:
        raise ValueError("target must be one of the standard segments")

    days_pool = available_days or [1, 2, 3, 4, 5]
    target_key = (int(target.day), str(target_segment))
    all_keys = [(int(d), str(seg)) for d in days_pool for seg in segments]
    non_target_keys = [k for k in all_keys if k != target_key]
    if not non_target_keys:
        raise ValueError("No non-target windows available; increase days or segments")

    is_unanchored = outlier_prob > 0 and random.random() < outlier_prob
    if is_unanchored:
        k = random.choice(all_keys)
        if k == target_key:
            return _build_agent_tag_from_windows([target])
        return _build_agent_tag_from_windows([_build_standard_window(day=int(k[0]), segment=str(k[1]), is_target=False)])

    total_windows = 3 if (random.random() < target_3_tag_prob) else 2

    windows: List[AvailabilityWindow] = []
    chosen: set[tuple[int, str]] = set()

    windows.append(target)
    chosen.add(target_key)
    extras_needed = max(0, total_windows - 1)

    # Avoid creating "target day all day" for inliers: allow at most 1 extra on the target day.
    has_target_day_extra = False
    for _ in range(extras_needed):
        candidates = [k for k in non_target_keys if k not in chosen]
        if not candidates:
            break

        if has_target_day_extra:
            candidates = [k for k in candidates if not (k[0] == target_key[0] and k[1] != target_key[1])]
            if not candidates:
                break

        k = random.choice(candidates)
        chosen.add(k)
        if k[0] == target_key[0] and k[1] != target_key[1]:
            has_target_day_extra = True
        windows.append(_build_standard_window(day=int(k[0]), segment=str(k[1]), is_target=False))

    return _build_agent_tag_from_windows(windows)


def generate_tagged_minutes_schedule(
    minutes_unit: int = 10,
    days: int = 5,
    busy_ratio: float = 0.85,
    free_ratio_target: float = 1.0,
    free_ratio_other: float = 0.7,
    outlier_prob: float = 0.02,
    target_3_tag_prob: float = 0.10,
    target_window: AvailabilityWindow | None = None,
    agent_tag_override: Dict | None = None,
    member_id: int = 1,
    member_name: str = "Member1",
    tag_mode: str | None = None,
) -> TaggedMinutesResult:
    end_time = days * 24 * 60 // minutes_unit
    generator = create_schedule_generator(
        time_unit="minutes",
        start_time=0,
        end_time=end_time,
        week_day=5,
        minutes_unit=minutes_unit,
    )

    factor = 60 // minutes_unit
    rest_times = {
        "breakfast": (7 * factor, 8 * factor),
        "lunch": (12 * factor, 13 * factor),
        "lunch break": (13 * factor, 14 * factor),
        "dinner": (18 * factor, 19 * factor),
        "dinner break": (19 * factor, 20 * factor),
        "sleep": (0 * factor, 7 * factor),
    }

    original_schedule = generator.generate(
        rest_times=rest_times,
        descriptions_busy=["work", "study", "meeting", "exercise", "shopping", "reading", "watch movie", "do housework"],
        member_id=member_id,
        member_name=member_name,
        busy_ratio=busy_ratio,
    )

    if target_window is None:
        target_window = _choose_target_window(days=days)
    available_days = _available_days(days)

    if agent_tag_override is not None:
        agent_tag = agent_tag_override
    else:
        agent_tag = _sample_agent_availability_tag(
            target=target_window,
            available_days=available_days,
            outlier_prob=outlier_prob,
            target_3_tag_prob=target_3_tag_prob,
        )
    windows = [AvailabilityWindow(**w) for w in agent_tag.get("windows", [])]

    final_schedule = Schedule(
        original_schedule.start_time,
        original_schedule.end_time,
        original_schedule.time_unit,
        original_schedule.member_id,
        original_schedule.member_name,
        original_schedule.week_day,
    )
    final_schedule.activities = original_schedule.activities.copy()

    ranges = _expand_windows_to_ranges(final_schedule, windows)
    tag_ranges = [(rs, re) for rs, re, _is_target, _label in ranges]
    removed = _remove_busy_activities_by_tag_and_outside(
        final_schedule,
        tag_ranges=tag_ranges,
        free_ratio_in_tag=free_ratio_target,
        free_ratio_outside=free_ratio_other,
    )

    final_schedule.tags = [
        {"type": "target_intersection", "value": target_window.__dict__},
        {"type": "agent_tag", "value": agent_tag.get("name", "")},
        {"type": "tag_windows", "value": agent_tag.get("windows", [])},
    ]
    if tag_mode is not None:
        final_schedule.tags.append({"type": "tag_mode", "value": tag_mode})

    final_schedule.busy_ratio = _compute_busy_ratio(final_schedule, original_schedule.total_slots)

    print(
        f"[{member_name}] target={target_window.label} tag={agent_tag.get('name')} removed_busy={removed} "
        f"busy_ratio={final_schedule.busy_ratio:.2%}"
    )

    return TaggedMinutesResult(
        original_schedule=original_schedule,
        final_schedule=final_schedule,
        target_window=target_window,
        agent_tag=agent_tag,
        busy_ratio=busy_ratio,
        free_ratio_target=free_ratio_target,
        free_ratio_other=free_ratio_other,
        tag_mode=tag_mode,
    )


def generate_multiple_tagged_minutes_schedules(
    num_agents: int = 5,
    busy_ratios: List[float] | None = None,
    minutes_unit: int = 10,
    days: int = 5,
    free_ratio_target: float = 1.0,
    free_ratio_other: float = 0.7,
    outlier_prob: float = 0.02,
    target_3_tag_prob: float = 0.10,
    target_day: int | None = None,
    target_segment: str | None = None,
) -> List[TaggedMinutesResult]:
    if busy_ratios is None:
        busy_ratios = [0.85, 0.80, 0.75]

    target_window = _choose_target_window(
        days=days,
        target_day=target_day,
        target_segment=target_segment,
    )

    # `outlier_prob` is scenario-level:
    # - triggered => each agent gets ONE random tag window (no enforced common window)
    # - not triggered => anchored mode (target window is the ONLY common tag)
    tag_mode = "anchored_shared_target"
    if outlier_prob > 0 and random.random() < outlier_prob:
        tag_mode = "random_single_tag"

    if tag_mode == "anchored_shared_target":
        assigned_windows = _assign_agent_tag_windows(
            num_agents=num_agents,
            days=days,
            target_window=target_window,
            target_3_tag_prob=target_3_tag_prob,
        )
    else:
        segments = list(SEGMENT_RANGES_HOURS.keys())
        target_key = (int(target_window.day), str(_segment_from_window(target_window)))
        all_keys = [(int(d), str(seg)) for d in range(1, days + 1) for seg in segments]
        assigned_windows = []
        for _ in range(num_agents):
            k = random.choice(all_keys)
            if k == target_key:
                assigned_windows.append([target_window])
            else:
                assigned_windows.append([_build_standard_window(day=int(k[0]), segment=str(k[1]), is_target=False)])

    results: List[TaggedMinutesResult] = []
    for i in range(1, num_agents + 1):
        busy_ratio = random.choice(busy_ratios)
        agent_tag = _build_agent_tag_from_windows(assigned_windows[i - 1])
        results.append(
            generate_tagged_minutes_schedule(
                minutes_unit=minutes_unit,
                days=days,
                busy_ratio=busy_ratio,
                free_ratio_target=free_ratio_target,
                free_ratio_other=free_ratio_other,
                target_window=target_window,
                agent_tag_override=agent_tag,
                member_id=i,
                member_name=f"Member{i}",
                tag_mode=tag_mode,
            )
        )
    return results


def save_tagged_minutes_schedules(
    results: List[TaggedMinutesResult],
    output_dir: str | None = None,
    task_type: str | None = None,
    days: int = 5,
    save_excel: bool = True,
) -> Tuple[str, List[str]]:
    if not results:
        raise ValueError("results cannot be empty")

    if task_type is None:
        task_type = TaskType.MEETING.value

    if output_dir is None:
        raise ValueError("output_dir must be provided (the caller is responsible for building the directory structure).")

    os.makedirs(output_dir, exist_ok=True)

    fixed_start_date = "2024-01-01"
    final_json_paths: List[str] = []

    def _export_schedule_excel_english(schedule: Schedule, path: str, start_date: str):
        """
        Export an English Excel view of a Schedule using the tagged schedule layout.
        """
        try:
            from openpyxl import Workbook
            from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
            from openpyxl.utils import get_column_letter
        except ModuleNotFoundError as e:
            raise SystemExit(
                f"Missing dependency: {getattr(e, 'name', str(e))}\n"
                "Please install openpyxl to export .xlsx files.\n"
                "Example: pip install openpyxl\n"
            )

        if not path.endswith(".xlsx"):
            path += ".xlsx"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

        # Time configuration
        if schedule.time_unit == "hours":
            minutes_unit = 60
        elif isinstance(schedule.time_unit, str) and schedule.time_unit.startswith("minutes_"):
            minutes_unit = int(schedule.time_unit.split("_")[1])
        else:
            raise ValueError(f"Unsupported time_unit for Excel export: {schedule.time_unit}")

        units_per_day = schedule._unit_per_day()
        total_units = schedule.end_time - schedule.start_time
        total_days = (total_units + units_per_day - 1) // units_per_day if total_units > 0 else 0

        # Build labels
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        time_labels: List[str] = []
        for i in range(units_per_day):
            minutes = ((schedule.start_time + i) * minutes_unit) % (24 * 60)
            hh = minutes // 60
            mm = minutes % 60
            time_labels.append(f"{hh:02d}:{mm:02d}")

        day_labels: List[str] = []
        for i in range(total_days):
            week_count = i // schedule.week_day if schedule.week_day else 0
            day_offset = i + week_count * (7 - schedule.week_day) if schedule.week_day and schedule.week_day < 7 else i
            current_date = start_dt + timedelta(days=day_offset)
            day_labels.append(current_date.strftime("%Y-%m-%d (%a)"))

        wb = Workbook()
        ws = wb.active
        ws.title = schedule.member_name[:31] if schedule.member_name else "Schedule"
        ws.freeze_panes = "B2"

        header_font = Font(bold=True)
        align = Alignment(horizontal="center", vertical="center", wrap_text=True)
        thin = Side(style="thin", color="D0D0D0")
        border = Border(left=thin, right=thin, top=thin, bottom=thin)

        fill_rest = PatternFill("solid", fgColor="E6E6E6")
        fill_busy = PatternFill("solid", fgColor="FFF2CC")
        fill_free = PatternFill("solid", fgColor="DDEBF7")

        def _cell_text(act: Dict) -> str:
            desc = act.get("description", "") or ""
            at = act.get("activity_type")
            at_str = at.value if hasattr(at, "value") else str(at)
            if "REST" in at_str:
                return f"Rest: {desc.replace('Rest: ', '')}"
            if "BUSY" in at_str:
                return desc.replace("Busy: ", "")
            if "FREE" in at_str:
                return f"Free: {desc.replace('Free: ', '')}"
            return desc

        def _cell_fill(act: Dict):
            at = act.get("activity_type")
            at_str = at.value if hasattr(at, "value") else str(at)
            if "REST" in at_str:
                return fill_rest
            if "BUSY" in at_str:
                return fill_busy
            if "FREE" in at_str:
                return fill_free
            return None

        # Header row/col
        ws.cell(row=1, column=1, value="Time").font = header_font
        ws.cell(row=1, column=1).alignment = align
        ws.cell(row=1, column=1).border = border

        for j, label in enumerate(day_labels, start=2):
            c = ws.cell(row=1, column=j, value=label)
            c.font = header_font
            c.alignment = align
            c.border = border

        for i, label in enumerate(time_labels, start=2):
            c = ws.cell(row=i, column=1, value=label)
            c.font = header_font
            c.alignment = align
            c.border = border

        # Column widths
        ws.column_dimensions["A"].width = 10
        for j in range(2, total_days + 2):
            ws.column_dimensions[get_column_letter(j)].width = 22

        # Fill activities (merge vertical blocks inside each day column)
        for act in schedule.activities:
            start = max(int(act.get("start_time", 0)), schedule.start_time)
            end = min(int(act.get("end_time", 0)), schedule.end_time)
            if end <= start:
                continue

            text = _cell_text(act)
            fill = _cell_fill(act)

            cur = start
            while cur < end:
                day_idx = (cur - schedule.start_time) // units_per_day
                day_start = schedule.start_time + day_idx * units_per_day
                day_end = min(day_start + units_per_day, schedule.end_time)
                seg_end = min(end, day_end)

                start_idx = cur - day_start
                end_idx = seg_end - day_start

                row1 = 2 + start_idx
                row2 = 2 + end_idx - 1
                col = 2 + day_idx
                if col < 2 or col > total_days + 1:
                    break

                top = ws.cell(row=row1, column=col, value=text)
                top.alignment = align
                top.border = border
                if fill is not None:
                    top.fill = fill

                if row2 > row1:
                    ws.merge_cells(start_row=row1, start_column=col, end_row=row2, end_column=col)

                cur = seg_end

        # Light border for the whole grid (including empty cells)
        for r in range(1, units_per_day + 2):
            for c in range(1, total_days + 2):
                cell = ws.cell(row=r, column=c)
                if cell.border != border:
                    cell.border = border
                if cell.alignment is None:
                    cell.alignment = align

        wb.save(path)

    for r in results:
        original_json_path = os.path.join(output_dir, f"{r.member_name}_original_schedule.json")
        r.original_schedule.to_json(original_json_path, include_tags=False)

        final_json_path = os.path.join(output_dir, f"{r.member_name}_final_schedule.json")
        r.final_schedule.to_json(final_json_path, include_tags=True)
        final_json_paths.append(final_json_path)

        if save_excel:
            _export_schedule_excel_english(
                r.original_schedule,
                os.path.join(output_dir, f"{r.member_name}_original_schedule.xlsx"),
                fixed_start_date,
            )
            _export_schedule_excel_english(
                r.final_schedule,
                os.path.join(output_dir, f"{r.member_name}_final_schedule.xlsx"),
                fixed_start_date,
            )

        def _count_busy(schedule: Schedule) -> int:
            c = 0
            for act in schedule.activities:
                if _is_busy_activity(act):
                    c += 1
            return c

        info = {
            "member_id": r.member_id,
            "member_name": r.member_name,
            "tag_mode": getattr(r, "tag_mode", None),
            "target_intersection": r.target_window.__dict__,
            "busy_ratio_input": r.busy_ratio,
            "busy_ratio_final": getattr(r.final_schedule, "busy_ratio", None),
            "free_ratio_target": r.free_ratio_target,
            "free_ratio_other": r.free_ratio_other,
            "agent_tag": r.agent_tag,
            "original_busy_activities": _count_busy(r.original_schedule),
            "final_busy_activities": _count_busy(r.final_schedule),
        }
        info_path = os.path.join(output_dir, f"{r.member_name}_info.json")
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=4)

        print(f"Saved {r.member_name}: {original_json_path}, {final_json_path}, {info_path}")

    stats = [
        {
            "member_id": r.member_id,
            "member_name": r.member_name,
            "tag_mode": getattr(r, "tag_mode", None),
            "target_intersection": r.target_window.__dict__,
            "agent_tag": r.agent_tag,
            "busy_ratio_final": getattr(r.final_schedule, "busy_ratio", None),
        }
        for r in results
    ]
    stats_path = os.path.join(output_dir, "statistics.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=4)

    return output_dir, final_json_paths


def generate_ground_truth(
    output_dir: str,
    meeting_duration: int,
    duty_duration: int,
    task_type: str | None = None,
    limit_per_type: int = 100,
) -> Dict:
    gt = GroundTruth()
    files = glob.glob(os.path.join(output_dir, "Member*_final_schedule.json"))
    if not files:
        print(f"No Member*_final_schedule.json found under: {output_dir}")
        return {}

    if not gt.load_team_schedule(files):
        print("Failed to load team schedules, exiting.")
        return {}

    task_specs = []
    if task_type is None or task_type == TaskType.MEETING.value:
        task_specs.append(
            {
                "type": TaskType.MEETING.value,
                "name": "Project weekly meeting",
                "duration": meeting_duration,
                "description": "Discuss project progress and issues",
            }
        )
    if task_type is None or task_type == TaskType.COLLABORATIVE_DUTY.value:
        task_specs.append(
            {
                "type": TaskType.COLLABORATIVE_DUTY.value,
                "name": "System monitoring duty",
                "duration": duty_duration,
                "description": "Monitor system status and handle alerts",
            }
        )

    all_plans = gt.find_all_task_plans(task_specs, limit_per_type=limit_per_type)
    if all_plans:
        plans_file = os.path.join(output_dir, "task_plans")
        gt.save_plans_to_json(all_plans, plans_file)
        print(f"Task plans saved to: {plans_file}")

    return all_plans


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Minute-resolution meeting generator with agent tags (target intersection randomly anchored to morning/afternoon/evening on Day 1..Day N)"
    )
    parser.add_argument("--days", type=int, default=5, help="Number of days to generate (default: 5)")
    parser.add_argument("--minutes-unit", type=_minutes_unit_type, default=10, help="Minutes per time unit (default: 10)")
    parser.add_argument("--num-agents", type=int, default=5, help="Number of members (default: 5)")
    parser.add_argument(
        "--busy-ratios",
        type=str,
        default="0.85,0.8,0.75",
        help="Comma-separated candidate busy ratios (default: 0.85,0.8,0.75)",
    )
    parser.add_argument("--free-ratio-target", type=float, default=0.85, help="Fraction of BUSY slots removed within all tag windows (default: 0.85)")
    parser.add_argument("--free-ratio-other", type=float, default=0.5, help="Fraction of BUSY slots removed outside tag windows (default: 0.5)")
    parser.add_argument(
        "--outlier-prob",
        type=float,
        default=0.05,
        help="Probability of a scenario without a shared tag (default: 0.05); each member receives one random tag window, without guaranteed convergence to the target",
    )
    parser.add_argument(
        "--target-3-tag-prob",
        dest="target_3_tag_prob",
        type=float,
        default=0.10,
        help="Probability of generating three tag windows (inlier: one target plus two arbitrary windows; default: 0.10)",
    )
    parser.add_argument("--target-all-day-prob", dest="target_3_tag_prob", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--fri-all-day-prob", dest="target_3_tag_prob", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--target-day", type=int, default=None, help="Fix the target intersection day (1..days); random by default")
    parser.add_argument("--target-weekday", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--target-segment",
        type=str,
        default=None,
        choices=["morning", "afternoon", "evening"],
        help="Fix the target intersection period (morning/afternoon/evening); random by default",
    )
    # Backward-compat (meeting-only now; these are ignored if provided)
    parser.add_argument("--task-type", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--duty-duration", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--meeting-duration", type=int, default=20, help="Meeting duration in minutes (default: 20)")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory (default: incrementing numeric directories 1/2/3...)")
    parser.add_argument("--no-excel", action="store_true", help="Skip Excel export; save JSON only")
    parser.add_argument("--delete-candidates", action="store_true", help="Eliminate candidates to control the number of solutions")
    parser.add_argument("--candidate-num", type=int, default=2, help="Number of candidates to retain (default: 2)")
    parser.add_argument(
        "--protected-candidate-ratio",
        type=float,
        default=None,
        help="Prefer this fraction of retained solutions from the candidate group: solutions in the target window for anchored mode, or the chronologically later half for random-tag mode",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed (unset by default)")

    args = parser.parse_args()
    if args.seed is not None:
        random.seed(args.seed)

    task_type = TaskType.MEETING.value

    if args.target_day is None and args.target_weekday is not None:
        # Backward-compat: map old weekday(0..4) to Day(1..5)
        try:
            args.target_day = int(args.target_weekday) + 1
        except Exception:
            raise ValueError("target-weekday must be an integer")

    if not (0.0 <= args.free_ratio_target <= 1.0):
        raise ValueError("free-ratio-target must be in [0, 1]")
    if not (0.0 <= args.free_ratio_other <= 1.0):
        raise ValueError("free-ratio-other must be in [0, 1]")
    if not (0.0 <= args.outlier_prob < 1.0):
        raise ValueError("outlier-prob must be in [0, 1)")
    if not (0.0 <= args.target_3_tag_prob < 1.0):
        raise ValueError("target-3-tag-prob must be in [0, 1)")
    if args.protected_candidate_ratio is not None and not (0.0 <= args.protected_candidate_ratio <= 1.0):
        raise ValueError("protected-candidate-ratio must be in [0, 1]")

    busy_ratios = _parse_float_list(args.busy_ratios) or [0.85, 0.80, 0.75]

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

    if args.output_dir:
        output_dir = args.output_dir
        os.makedirs(output_dir, exist_ok=True)
    else:
        time_unit_dir = results[0].original_schedule.time_unit
        base_dir = os.path.join(
            PROJECT_ROOT,
            task_type,
            time_unit_dir,
            f"{args.days}days",
            str(args.candidate_num),
        )
        output_dir = _next_numeric_dir(base_dir)
        os.makedirs(output_dir, exist_ok=True)

    output_dir, _final_paths = save_tagged_minutes_schedules(
        results,
        output_dir=output_dir,
        task_type=task_type,
        days=args.days,
        save_excel=not args.no_excel,
    )
    print(f"\nOutput directory: {os.path.abspath(output_dir)}")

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
        generate_ground_truth(
            output_dir=output_dir,
            meeting_duration=args.meeting_duration,
            duty_duration=0,
            task_type=task_type,
            limit_per_type=1_000_000,
        )


if __name__ == "__main__":
    main()
