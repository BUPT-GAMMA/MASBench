"""Five-day, ten-minute calendars. Feasibility is independent of the leader."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

DAYS = 5
MINUTES = 10
DURATION = 20
UNITS = 1440 // MINUTES
# The leader reports one interval. A clock without an end is safe to expand
# only when the rest of the conclusion cannot specify a different duration.
DAY_SLOT = re.compile(
    r"(?:meeting(?:\s+time)?|slot|agreed(?:\s+time)?)?\s*[:\-]?\s*"
    r"Day\s+(?P<day>[0-9]{1,2})\s*[,:-]?\s*(?:(?:starting\s+at|at|from)\s+)?"
    r"(?P<start>[0-9]{1,2}:[0-9]{2})"
    r"(?:\s*(?:[-–—]|to|until|ending\s+at)\s*(?P<end>[0-9]{1,2}:[0-9]{2}))?"
    r"(?:\s*(?:,\s*)?(?P<paren>\()?\s*(?:for\s+|duration\s*:\s*)?"
    r"(?P<duration>[0-9]{1,3})\s*-?\s*min(?:ute)?s?\.?\s*(?(paren)\)))?[.!]?",
    re.I,
)


def minutes(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{1,2}:\d{2}", value):
        return None
    h, m = map(int, value.split(":"))
    if (h < 24 and m < 60) or (h == 24 and m == 0):
        return h * 60 + m
    return None


def clock(n):
    return f"{n // 60:02d}:{n % 60:02d}"


def slot(day, start, end=None):
    """Validate the day and start. If no end was supplied, apply the task duration."""
    if isinstance(day, str) and re.fullmatch("[0-9]{1,2}", day):
        day = int(day)
    begin = minutes(start)
    if type(day) is not int or not 1 <= day <= DAYS or begin is None or begin % MINUTES:
        return None
    finish = begin + DURATION if end is None else minutes(end)
    if finish != begin + DURATION or finish > 1440:
        return None
    return (day, clock(begin), clock(finish))


def _report_window(report):
    """Normalize the leader's text identically for vote and calendar checks."""
    if not isinstance(report, str) or not report.strip():
        return None, "no_slot"
    days = re.findall(r"\bDay\s+([0-9]{1,2})\b", report, re.I)
    times = re.findall(r"\b[0-9]{1,2}:[0-9]{2}\b", report)
    if len(days) > 1 or len(times) > 2:
        return None, "ambiguous"
    if len(days) != 1 or not times:
        return None, "no_slot"
    match = DAY_SLOT.fullmatch(report.strip())
    if not match or (match["duration"] and int(match["duration"]) != DURATION):
        return None, "invalid_window"
    in_text = slot(match["day"], match["start"], match["end"])
    if in_text is None:
        return None, "invalid_window"
    return in_text, "regex" if match["end"] else "start_only"


def parse_report(report, extraction):
    """A start alone needs a matching extraction. Only full intervals can fall back."""
    in_text, source = _report_window(report)
    if in_text is None:
        return None, source
    if isinstance(extraction, dict) and extraction.get("found") is True:
        proposed = slot(extraction.get("day"), extraction.get("start_time"), extraction.get("end_time"))
        if proposed == in_text:
            return proposed, "llm"
    if source == "regex":
        return in_text, "regex"
    return None, "no_slot"


def ratified(report, candidates, replies):
    """Check the claimed voting outcome against the ordered public vote vectors."""
    selected, _ = _report_window(report)
    if selected is None or len(replies) != 5 or selected not in candidates:
        return False
    index = candidates.index(selected)
    for fields in replies:
        votes = fields.get("v") if isinstance(fields, dict) else None
        if not isinstance(votes, list) or len(votes) != len(candidates):
            return False
        if any(type(v) is not int or v not in (0, 1) for v in votes) or votes[index] != 1:
            return False
    return True


def busy_units(schedule):
    busy = set()
    for activity in schedule["activities"]:
        day = activity["date"]
        a, b = map(minutes, activity["duration"].split("-"))
        # Some released intervals use 00:00 for the end of the current day.
        if b == 0 and a:
            b = 1440
        if (
            type(day) is not int
            or not 1 <= day <= DAYS
            or a is None
            or b is None
            or not 0 <= a < b <= 1440
            or a % MINUTES
            or b % MINUTES
        ):
            raise ValueError(f"Invalid calendar block on day {day}")
        busy.update((day - 1) * UNITS + t for t in range(a // MINUTES, b // MINUTES))
    return busy


def feasible(schedules):
    busy = set().union(*(busy_units(s) for s in schedules))
    return {
        (t, t + 2)
        for t in range(UNITS * DAYS)
        if t % UNITS < UNITS - 1 and t not in busy and t + 1 not in busy
    }


def _valid_horizon(schedule):
    if schedule.get("time_unit") != f"minutes_{MINUTES}":
        return False
    # Calendars with only week_day need explicit slot bounds to establish the horizon.
    if "total_days" not in schedule:
        return (
            schedule.get("week_day") == DAYS
            and schedule.get("start_time") == 0
            and schedule.get("end_time") == DAYS * UNITS
        )
    return (
        schedule["total_days"] == DAYS
        and schedule.get("start_time", 0) == 0
        and schedule.get("end_time", DAYS * UNITS) == DAYS * UNITS
    )


@dataclass(frozen=True)
class Scenario:
    path: Path
    schedules: tuple
    solutions: dict
    digest: str

    @classmethod
    def load(cls, folder):
        path = Path(folder).resolve()
        files = sorted(path.glob("Member*_final_schedule.json"))
        schedules = tuple(json.loads(f.read_text(encoding="utf-8")) for f in files)
        if (
            len(files) != 5
            or [s["member_name"] for s in schedules] != [f"Member{i}" for i in range(1, 6)]
            or not all(_valid_horizon(s) for s in schedules)
        ):
            raise ValueError("Expected five ordered members, five days and ten-minute units")
        gt = path / "task_plans"
        if not gt.exists():
            gt = gt.with_suffix(".json")
        meeting = json.loads(gt.read_text(encoding="utf-8"))["meeting"]
        solutions = {(s["start_time"], s["end_time"]): s["solution_id"] for s in meeting["solutions"]}
        if (
            any(type(x) is not int for pair in solutions for x in pair)
            or len(set(solutions.values())) != len(solutions)
            or len(solutions) not in (2, 3, 4, 5)
            or len(solutions) != len(meeting["solutions"])
            or meeting["duration"] != 2
            or set(solutions) != feasible(schedules)
        ):
            raise ValueError("The reference windows do not match the five calendars")
        digest = sha256(json.dumps([schedules, meeting], sort_keys=True).encode()).hexdigest()
        return cls(path, schedules, solutions, digest)

    @property
    def level(self):
        return "simple" if len(self.solutions) >= 4 else "complex"

    def evaluate(self, agreed: bool, report: str, extraction: dict):
        choice, method = parse_report(report, extraction) if agreed else (None, "no_agreement")
        normalized = {"task_type": "meeting", "slots": []}
        result = dict(
            status="no_slot" if agreed else "no_consensus",
            slot_source=method,
            normalized_result=normalized,
            slot_extraction=extraction,
            matched_solution_ids=[],
        )
        if choice is not None:
            day, start, end = choice
            normalized["slots"].append(dict(day=day, start_time=start, end_time=end))
            a = (day - 1) * UNITS + minutes(start) // MINUTES
            b = a + DURATION // MINUTES
            result.update(status="mismatch", chosen_slot_units={"start": a, "end": b})
            if (a, b) in self.solutions:
                result.update(status="ok", matched_solution_ids=[self.solutions[a, b]])
        return result
