"""Task-specific memory and protocol. No member sees another member's calendar."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json

from .scoring import DAYS, DURATION, MINUTES, UNITS, busy_units, minutes, slot

TASK = (
    "Find one continuous 20-minute meeting for all five members on days 1 to 5. "
    "Start and end on ten-minute boundaries. Use Day N HH:MM-HH:MM. "
    "Share specific decisions and proposals only, never a full calendar."
)
BLOCKS = "Morning 08:00-12:00, Afternoon 14:00-18:00, Evening 20:00-24:00"
PHASES = ("DISCUSS", "COLLECT", "VOTE")


def dump(item):
    return json.dumps(item, ensure_ascii=False, separators=(",", ":"))


def checked_intervals(values, day, busy):
    intervals = []
    for value in values if isinstance(values, list) else ():
        if not isinstance(value, str) or value.count("-") != 1:
            continue
        a, b = [minutes(t.strip()) for t in value.split("-")]
        if a is None or b is None or a % MINUTES or b % MINUTES or b - a < DURATION:
            continue
        if any((day - 1) * UNITS + t in busy for t in range(a // MINUTES, b // MINUTES)):
            continue
        if value not in intervals:
            intervals.append(value)
    return intervals


def preprocess(api, schedules, mode):
    """Both calls run privately. A day with no validated interval stays empty."""

    def one_day(job):
        s, day = job
        actor = s["member_name"]
        activities = [a["duration"] for a in s["activities"] if a["date"] == day]
        gaps = api.request(
            "preprocess",
            actor,
            0,
            f"Day {day}. Busy intervals: {dump(activities)}. List all free gaps within "
            '00:00-24:00. An end at midnight means 24:00. Return JSON {"all_gaps":["HH:MM-HH:MM"]}.',
            operation=f"gaps:{day}",
        ).fields.get("all_gaps", [])
        choices = api.request(
            "preprocess",
            actor,
            0,
            f"Day {day}. Keep gaps of at least 20 minutes from {dump(gaps)}. "
            'Return JSON {"valid_slots":["HH:MM-HH:MM"]}.',
            operation=f"filter:{day}",
        ).fields.get("valid_slots", [])
        return actor, day, checked_intervals(choices, day, busy_units(s))

    jobs = [(s, day) for s in schedules for day in range(1, DAYS + 1)]
    if mode == "parallel":
        with ThreadPoolExecutor(max_workers=5) as pool:
            results = list(pool.map(one_day, jobs))
    else:
        results = list(map(one_day, jobs))
    calendars = {s["member_name"]: {} for s in schedules}
    for actor, day, choices in results:
        calendars[actor][day] = choices
    return calendars


def _slots(values):
    valid = []
    for value in values if isinstance(values, list) else ():
        if isinstance(value, list) and len(value) == 3:
            parsed = slot(*value)
            if parsed is not None and parsed not in valid:
                valid.append(parsed)
    return valid


@dataclass
class SharedMemory:
    candidates: list = field(default_factory=list)
    rejected: list = field(default_factory=list)
    blocks: list = field(default_factory=list)
    phase: str = "DISCUSS"
    instruction: str = ""

    def public(self, phased):
        info = dict(
            candidate_slots=self.candidates, rejected_slots=self.rejected, instruction=self.instruction
        )
        if phased:
            info.update(phase=self.phase, broad_time_blocks=self.blocks)
        return dump(info)

    def update(self, api, turn, messages, instruction, phased):
        request = (
            f"Update only the public negotiation state. Previous: {self.public(phased)}\n"
            f"Messages: {dump(messages)}\nLeader instruction: {instruction}\n"
            'Return JSON with "candidate_slots" and "rejected_slots" as lists of '
            '[day,"HH:MM","HH:MM"]. Preserve unresolved proposals and all rejections. '
            "One rejection rules out a slot. Remove duplicates."
        )
        if phased:
            request += ' Also return "broad_time_blocks" as a ranked list of [day,block name].'
        update = api.request("memory", "State", turn, request).fields
        self.instruction = instruction
        for item in _slots(update.get("rejected_slots")):
            if item not in self.rejected:
                self.rejected.append(item)
        proposals = _slots(update.get("candidate_slots"))
        # During collection the public numbered list must consist of actual proposals.
        if phased and self.phase == "COLLECT":
            offered = []
            for item in messages:
                for option in _slots(json.loads(item["message"]).get("p")):
                    if option not in offered:
                        offered.append(option)
            ordered = [x for x in proposals if x in offered]
            proposals = ordered + [x for x in offered if x not in ordered]
        elif phased:
            proposals = []
        else:
            proposals = self.candidates + [x for x in proposals if x not in self.candidates]
        self.candidates = [x for x in proposals if x not in self.rejected]
        if phased:
            if isinstance(update.get("broad_time_blocks"), list) and update["broad_time_blocks"]:
                self.blocks = update["broad_time_blocks"][:2]
            # Phase order is part of the protocol, even if the updater suggests a shortcut.
            self.phase = "VOTE" if self.phase == "COLLECT" and self.candidates else "COLLECT"


def member_prompt(name, private, history, config, memory, turn, limit):
    public = config.memory != "recent_dialogue"
    prompt = (
        f"{TASK}\nYou are {name}. Round {turn}/{limit}.\n"
        f"Your private information: {private}\nPublic dialogue: {dump(history)}\n"
    )
    if public:
        prompt += f"Public state: {memory.public(config.protocol == 'phased')}\n"
    if config.protocol == "phased":
        phase = memory.phase
        instructions = {
            "DISCUSS": f"Rank day/block pairs by total free minutes ({BLOCKS}). "
            'Return the top three as JSON {"blocks":[[1,"Morning"],...]}.',
            "COLLECT": f"Use the ranked blocks ({BLOCKS}). Propose two valid windows in the "
            "first and one in the second if possible. Favor hours with few peer proposals. "
            'Return JSON {"p":[[day,"HH:MM","HH:MM"],...]}.',
            "VOTE": "For each numbered candidate in order, vote 1 if free for the whole interval, "
            'otherwise 0. Return JSON {"v":[1,0,...]}.',
        }
        return prompt + f"Phase {phase}. " + instructions[phase]
    prompt += (
        "Address pending candidates first. Confirm only slots you can attend in full. "
        "Avoid previously rejected slots. Propose alternatives if needed. "
    )
    if config.protocol == "format":
        return prompt + (
            'Return a single JSON object {"votes":[[day,start,end,0_or_1],...],'
            '"proposals":[[day,start,end],...]}.'
        )
    return prompt + "Speak in plain text."


def agreement_prompt(messages, memory, phased):
    rule = "Check that all five members agree on the same complete slot."
    if phased:
        rule = {
            "DISCUSS": "Rank blocks by the number of members reporting them, breaking ties by "
            "earlier day and time. Ask for two slots in the first and one in the second. "
            "Set is_complete to false.",
            "COLLECT": "Remove duplicates, rejections, off-grid and wrong-duration proposals. "
            "Number remaining candidates for voting. Set is_complete to false.",
            "VOTE": "Check the five vote vectors. Report one candidate only if all five votes "
            "for it equal 1. Otherwise reject failed candidates and request another collection.",
        }[memory.phase]
    return (
        f"{TASK}\nYou are the leader. Use only public information. {rule}\n"
        f"State: {memory.public(phased)}\nRound messages: {dump(messages)}\n"
        'Return JSON {"is_complete":false,"conclusion":"...","next_instruction":"..."}. '
        "If complete, set is_complete to true and include just one Day N HH:MM-HH:MM in conclusion."
    )
