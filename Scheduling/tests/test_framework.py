"""Calendar, negotiation, retry and vote checks with scripted responses."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main

from scheduling.backend import Backend
from scheduling.framework import run_meeting
from scheduling.mechanisms import checked_intervals, SharedMemory
from scheduling.scoring import Scenario, parse_report, ratified, slot, busy_units

ROOT = Path(__file__).resolve().parents[1] / "meeting/minutes_10/5days"
DAY5 = ROOT / "4/2"
WINDOW = (5, "08:40", "09:00")
REPORT = "Day 5 08:40-09:00"


class Client:
    def __init__(self, fn):
        self.fn = fn
        self.prompts = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        prompt = kwargs["messages"][0]["content"]
        self.prompts.append(prompt)
        reply = self.fn(prompt)
        if isinstance(reply, Exception):
            raise reply
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return dict(
            choices=[dict(message=dict(content=content))],
            usage=dict(
                prompt_tokens=2,
                completion_tokens=8,
                total_tokens=10,
                completion_tokens_details=dict(reasoning_tokens=3),
            ),
        )


def answer(prompt):
    if prompt.startswith("Day ") and "all_gaps" in prompt:
        return {"all_gaps": ["08:40-09:00"]}
    if prompt.startswith("Day "):
        return {"valid_slots": ["08:40-09:00"]}
    if prompt.startswith("Extract one agreed"):
        return {"found": True, "day": 5, "start_time": "08:40"}
    if "You are the leader" in prompt:
        return {"is_complete": True, "conclusion": REPORT}
    if prompt.startswith("Update only"):
        return {"candidate_slots": [WINDOW], "rejected_slots": [], "broad_time_blocks": [[5, "Morning"]]}
    if "Phase DISCUSS." in prompt:
        return {"blocks": [[5, "Morning"]]}
    if "Phase COLLECT." in prompt:
        return {"p": [WINDOW, WINDOW]}
    if "Phase VOTE." in prompt:
        return {"v": [1]}
    if "Return a single JSON" in prompt:
        return {"proposals": [WINDOW], "votes": []}
    return "Yes, " + REPORT


class TestScoring(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenario = Scenario.load(DAY5)

    def test_appendix_reference(self):
        self.assertEqual(self.scenario.level, "simple")
        self.assertEqual(
            self.scenario.solutions, {(628, 630): 0, (629, 631): 1, (630, 632): 2, (661, 663): 3}
        )
        self.assertEqual(self.scenario.evaluate(True, REPORT, {})["status"], "ok")

    def test_agreement_and_feasibility_are_independent(self):
        for agreement, text, expected in [
            (False, REPORT, "no_consensus"),
            (True, "Day 5 07:00-07:20", "mismatch"),
            (True, "Day 5 08:40-09:10", "no_slot"),
            (True, "Day 5 08:43-09:03", "no_slot"),
            (True, REPORT + " or Day 5 08:50-09:10", "no_slot"),
            (True, "No choice", "no_slot"),
        ]:
            checked = self.scenario.evaluate(
                agreement, text, {"found": True, "day": 5, "start_time": "08:40"}
            )
            self.assertEqual(checked["status"], expected)

    def test_invalid_day_duration_and_boundary(self):
        for day, a, b in [
            (True, "08:40", "09:00"),
            (0, "08:40", "09:00"),
            (6, "08:40", "09:00"),
            (1, "23:50", None),
            (1, "12:65", None),
            (2, "24:00", None),
        ]:
            self.assertIsNone(slot(day, a, b))
        self.assertEqual(slot("2", "23:40"), (2, "23:40", "24:00"))

    def test_day_and_window_must_match_report(self):
        self.assertEqual(
            parse_report(REPORT, {"found": True, "day": 2, "start_time": "08:40"}), (WINDOW, "regex")
        )
        self.assertEqual(
            parse_report("Day 5 starting at 08:40", {"found": True, "day": 5, "start_time": "08:40"}),
            (WINDOW, "llm"),
        )
        self.assertIsNone(
            parse_report(
                "Day 5 at 08:40 ending at 09:15", {"found": True, "day": 5, "start_time": "08:40"}
            )[0]
        )
        self.assertIsNone(
            parse_report("Day 5 at 08:40", {"found": True, "day": 3, "start_time": "08:40"})[0]
        )

    def test_all_five_votes_must_match_the_same_candidate(self):
        candidates = [(5, "08:50", "09:10"), WINDOW]
        self.assertTrue(ratified(REPORT, candidates, [{"v": [0, 1]}] * 5))
        for bad in [[1, 0], [1], [1, True], [0, 1, 1], [], ["yes", "yes"]]:
            self.assertFalse(ratified(REPORT, candidates, [{"v": [1, 1]}] * 4 + [{"v": bad}]))
        self.assertFalse(ratified(REPORT, candidates, [{"v": [1, 1]}] * 4))

    def test_extracted_start_cannot_override_explicit_duration(self):
        scenario = Scenario.load(ROOT / "5/39")
        extraction = {"found": True, "day": 4, "start_time": "08:00"}
        candidates = [(4, "08:00", "08:20")]
        votes = [{"v": [1]}] * 5
        for report in [
            "Day 4 08:00",
            "Day 4 08:00 for 20 minutes",
            "Day 4 at 08:00 (20 min)",
            "Day 4 08:00-08:20",
            "Day 4 from 08:00 to 08:20",
        ]:
            with self.subTest(report=report):
                self.assertTrue(ratified(report, candidates, votes))
                self.assertEqual(scenario.evaluate(True, report, extraction)["status"], "ok")
        for report in [
            "Day 4 08:00 for 10 minutes",
            "Day 4 08:00 for ten minutes",
            "Day 4 08:00 (30 min)",
            "Day 4 08:00 for 0.5 hours",
            "Day 4 08:00-08:20 for 10 minutes",
            "Day 4 08:00 or 08:20",
            "Day 4 08:00–08:10",
            "Day 4 08:05-08:25",
            "Day 4 08:00 pm",
            "Day 4 08:00-8",
            "Day 4 08:00 for -20 minutes",
        ]:
            with self.subTest(report=report):
                self.assertFalse(ratified(report, candidates, votes))
                self.assertEqual(scenario.evaluate(True, report, extraction)["status"], "no_slot")
        self.assertIsNone(parse_report("Day 4 08:00", {})[0])
        self.assertIsNone(parse_report("Day 4 08:00", {**extraction, "end_time": "08:10"})[0])

    def test_availability_filter(self):
        busy = busy_units(self.scenario.schedules[0])
        available = checked_intervals(
            [
                "08:40-09:00",
                "08:40-09:00",
                "08:15-08:35",
                "bad",
                "08:10-08:30",
                "08:40-08:50",
                "08:20-09:30",
            ],
            5,
            busy,
        )
        self.assertEqual(available, ["08:40-09:00"])


class TestMeeting(TestCase):
    def evaluate(self, config, fn=answer, rounds=5, mode="serial"):
        self.client = Client(fn)
        self.api = Backend(self.client, "local")
        with TemporaryDirectory() as tmp:
            path, record = run_meeting(
                DAY5, self.api, configuration=config, logs_root=tmp, max_rounds=rounds, mode=mode
            )
            self.assertEqual(json.loads(path.read_text()), record)
            self.trace = [json.loads(s) for s in path.with_name("log.txt").read_text().splitlines()]
            return record

    def test_all_five_conditions_and_ablations(self):
        for config in ("base", "cross_round", "memory", "memory_format", "memory_protocol"):
            with self.subTest(config=config):
                row = self.evaluate(config)
                usage = row["benchmark"]["usage"]
                self.assertEqual(row["score"], 100)
                turns = 3 if config == "memory_protocol" else 1
                self.assertEqual(row["rounds_used"], turns)
                self.assertEqual(row["comm_tokens"], turns * 5 * 5)
                self.assertEqual(usage["message_count"], turns * 5)
                self.assertTrue(all(len(m["recipients"]) == 4 for m in usage["messages"]))
                self.assertEqual("memory" in usage["by_stage"], config != "base")
                self.assertEqual("preprocess" in usage["by_stage"], config.startswith("memory"))
                self.assertEqual(usage["end_to_end"]["total"], 10 * len(self.client.prompts))
                self.assertFalse(
                    any(
                        "Busy intervals by day" in x
                        for x in self.client.prompts
                        if "You are the leader" in x
                    )
                )
        self.assertEqual([t["phase"] for t in self.trace], ["DISCUSS", "COLLECT", "VOTE"])

    def test_interaction_order_and_private_preprocessing(self):
        self.evaluate("memory", mode="parallel")
        stages = self.api.ledger.report()["by_stage"]
        self.assertEqual(stages["preprocess"]["total"], 500)
        member = [p for p in self.client.prompts if "You are Member" in p]
        self.assertEqual(len(member), 5)
        for i, prompt in enumerate(member):
            self.assertEqual(prompt.count('"member":'), i)
            self.assertNotIn("Busy intervals by day", prompt)
        self.assertTrue(
            all(
                "Verified free intervals" not in p
                for p in self.client.prompts
                if "leader" in p and "You are Member" not in p
            )
        )

    def test_same_start_and_duration_rules_in_plain_and_phased_meetings(self):
        for config in ("base", "memory_protocol"):
            for suffix, score in (("", 100), (" for 20 minutes", 100), (" for 10 minutes", 0)):

                def leader(prompt):
                    if "You are the leader" in prompt:
                        return {"is_complete": True, "conclusion": "Day 5 08:40" + suffix}
                    return answer(prompt)

                with self.subTest(config=config, suffix=suffix):
                    result = self.evaluate(config, leader, 3)
                    self.assertEqual(result["score"], score)

    def test_no_unanimous_vote(self):
        def disagree(prompt):
            if "Member3." in prompt and "Phase VOTE." in prompt:
                return {"v": [0]}
            return answer(prompt)

        result = self.evaluate("memory_protocol", disagree, 4)
        self.assertFalse(result["completed"])
        self.assertEqual(result["score"], 0)
        self.assertNotIn("extract", result["benchmark"]["usage"]["by_stage"])
        self.assertEqual(self.trace[-1]["phase"], "COLLECT")

    def test_deadline_without_agreement(self):
        result = self.evaluate(
            "base",
            lambda p: {"is_complete": False} if "You are the leader" in p else answer(p),
            rounds=2,
        )
        self.assertEqual(result["evaluation"]["status"], "no_consensus")
        self.assertEqual(result["comm_tokens"], 50)
        self.assertEqual(result["score"], 0.0)
        self.assertEqual(result["eff"], 0)

    def test_malformed_json_retries_are_not_broadcast(self):
        def bad(prompt):
            return "oops" if "You are Member2." in prompt else answer(prompt)

        result = self.evaluate("memory_format", bad, 1)
        usage = result["benchmark"]["usage"]
        self.assertEqual(usage["message_count"], 4)
        self.assertEqual(usage["communication"], 20)
        self.assertEqual(usage["by_stage"]["message"]["visible"], 7 * 5)
        self.assertEqual(result["evaluation"]["status"], "no_consensus")

    def test_memory_keeps_rejections_and_filters_invented_candidates(self):
        memory = SharedMemory(phase="COLLECT")
        unknown = [4, "08:10", "08:30"]
        blocked = [4, "10:30", "10:50"]
        client = Client(lambda p: {"candidate_slots": [unknown, blocked], "rejected_slots": [blocked]})
        api = Backend(client, "local")
        memory.update(api, 2, [{"message": json.dumps({"p": [blocked, WINDOW, WINDOW]})}], "", True)
        self.assertEqual(memory.candidates, [WINDOW])
        self.assertEqual(memory.rejected, [tuple(blocked)])
        self.assertEqual(memory.phase, "VOTE")


if __name__ == "__main__":
    main()
