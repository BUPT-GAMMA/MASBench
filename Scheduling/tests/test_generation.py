"""Exercise the documented calendar generator and the independent meeting scorer."""

import json
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

from scheduling.scoring import Scenario, clock

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "data_generation/bulk_generate_minutes_generator.py"


class TestGeneratedCalendars(TestCase):
    def generate(self, days=5):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        result = run(
            [
                sys.executable, str(GENERATOR), "--days", str(days), "--minutes-unit", "10",
                "--num-agents", "5", "--meeting-duration", "20", "--delete-candidates",
                "--candidate-num", "4", "--target-count", "1", "--seed", "42",
                "--target-segment", "evening", "--target-day", str(days), "--outlier-prob", "0",
                "--output-dir", tmp.name, "--no-excel",
            ],
            cwd=ROOT, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout[-1000:] + result.stderr[-1000:])
        return Path(tmp.name) / f"meeting/minutes_10/{days}days/4/1"

    def test_generated_calendars_load_and_score(self):
        folder = self.generate()
        for i in range(1, 6):
            for kind in ("original", "final"):
                path = folder / f"Member{i}_{kind}_schedule.json"
                self.assertEqual(json.loads(path.read_bytes())["total_days"], 5)
            info = json.loads((folder / f"Member{i}_info.json").read_bytes())
            target = info["target_intersection"]
            self.assertEqual((target["day"], target["start_hour"], target["end_hour"]), (5, 20, 24))
            self.assertIn(target, info["agent_tag"]["windows"])
        case = Scenario.load(folder)
        self.assertEqual(len(case.solutions), 4)
        self.assertEqual(case.level, "simple")
        for (start, end), index in case.solutions.items():
            day, offset = divmod(start, 144)
            self.assertEqual(end - start, 2)
            report = f"Day {day + 1} {clock(offset * 10)}-{clock(offset * 10 + 20)}"
            self.assertEqual(case.evaluate(True, report, {})["matched_solution_ids"], [index])
            self.assertEqual(case.evaluate(False, report, {})["status"], "no_consensus")

    def test_week_length_does_not_determine_calendar_length(self):
        folder = self.generate(days=6)
        data = json.loads((folder / "Member1_final_schedule.json").read_bytes())
        self.assertEqual(data["total_days"], 6)
        with self.assertRaisesRegex(ValueError, "five days"):
            Scenario.load(folder)

    def test_week_day_only_requires_matching_bounds(self):
        folder = self.generate()
        paths = list(folder.glob("Member*_final_schedule.json"))
        for path in paths:
            data = json.loads(path.read_bytes())
            del data["total_days"]
            path.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(len(Scenario.load(folder).solutions), 4)
        member = paths[0]
        valid = json.loads(member.read_bytes())
        for patch in ({"total_days": 4}, {"end_time": 864}, {"start_time": 1}, {"week_day": 6}):
            with self.subTest(patch=patch):
                member.write_text(json.dumps({**valid, **patch}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "five days"):
                    Scenario.load(folder)
