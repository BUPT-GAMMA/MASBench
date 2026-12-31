"""Run from Reasoning/ with python -m unittest discover -s tests."""

import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from script.analyze_first_answer_protocol import analyze_first_answers
from src import run_asymmetric_agents as runner
from src.conversation import parse_answer
from src.metrics import (
    METRICS_VERSION,
    cal_f1_score,
    count_text_tokens,
    normalize_answer,
    rescore_run,
    score_sample,
)


def question(i, gold="The sky-sailor"):
    return dict(
        item_id=str(i),
        question=f"Q{i}",
        gold=gold,
        level="easy",
        context_a=[["X", ["one"]]],
        context_b=[["Y", ["two"]]],
    )


def sample(answer, tokens, level="easy"):
    return dict(
        ground_truth_answer="The sky-sailor",
        final_answer=answer,
        level=level,
        comm_tokens=tokens,
        f1_team=None,
    )


class ScoringTests(unittest.TestCase):
    def test_answer_normalization(self):
        self.assertEqual(
            normalize_answer("A_Turing-machine + An…École/the 42"), "turing machine école 42"
        )
        self.assertEqual(normalize_answer("Theater, anthems, atoms"), "theater anthems atoms")
        self.assertEqual(cal_f1_score("The sky-sailor", "SKY / sailor"), 1.0)

    def test_word_frequency(self):
        self.assertAlmostEqual(cal_f1_score("red red blue", "red blue blue"), 2 / 3)
        self.assertAlmostEqual(cal_f1_score("red blue", "blue"), 2 / 3)
        self.assertEqual(cal_f1_score("red", "blue"), 0)
        self.assertEqual(cal_f1_score("the", "an"), 0)

    def test_unanswered_is_distinct_from_incorrect(self):
        for pred in [None, "", "  ", parse_answer("<A> </A>"), parse_answer("<A>answer</A>")]:
            result = score_sample(sample(pred, 32))
            self.assertFalse(result["answer_recognized"])
            self.assertEqual(result["f1_team"], 0.0)
            self.assertEqual(result["comm_tokens"], 32)
        result = score_sample(sample("wrong", 12))
        self.assertTrue(result["answer_recognized"])
        self.assertEqual(result["f1_team"], 0.0)

    def test_legacy_counts_are_preserved(self):
        self.assertEqual(count_text_tokens("The Sky-Sailor"), 1)
        self.assertEqual(count_text_tokens("The Sky-Sailor", str.split), 2)
        # Reading a saved result preserves a missing count. No new delivery occurs.
        self.assertIsNone(score_sample(sample("Sky sailor", None))["comm_tokens"])

    def test_pooled_score_includes_unanswered_and_their_tokens(self):
        data = [sample("sky sailor", 40), sample(None, 60, "hard")]
        result = rescore_run({"samples": data, "average_f1": 1, "f1_per_1k_tokens": 5})
        self.assertIsNone(data[0]["f1_team"])
        self.assertEqual(result["num_samples_completed"], 2)
        self.assertEqual(result["num_unanswered"], 1)
        self.assertEqual(result["average_f1"], 0.5)
        self.assertEqual(result["average_f1_team"], 0.5)
        self.assertEqual(result["score"], 50)
        self.assertEqual(result["average_comm_tokens"], 50)
        self.assertEqual(result["eff"], 1000)
        self.assertEqual(result["f1_per_1k_tokens"], result["eff"])
        self.assertEqual(result["metrics_by_level"]["hard"]["score"], 0)
        self.assertEqual(result["metrics_by_level"]["easy"]["eff"], 2500)
        self.assertEqual(rescore_run({"samples": data * 3})["eff"], result["eff"])
        self.assertEqual(rescore_run(result), result)

    def test_unequal_level_sizes(self):
        data = [sample("sky sailor", 30), sample("sky sailor", 60), sample(None, 30, "hard")]
        result = rescore_run({"samples": data})
        self.assertAlmostEqual(result["score"], 200 / 3)
        self.assertAlmostEqual(result["eff"], 1000 * (200 / 3) / 40)

    def test_zero_cost_and_empty_run(self):
        run = rescore_run({"samples": [sample("sky sailor", 0)]})
        self.assertIsNone(run["eff"])
        self.assertEqual(run["score"], 100)
        empty = rescore_run({"samples": []})
        for field in ("score", "eff", "average_comm_tokens", "average_f1_team"):
            self.assertIsNone(empty[field])

    def test_corrupt_and_failed_records_are_not_scored_as_zero(self):
        bad = sample(None, 1)
        del bad["final_answer"]
        for row in (
            bad,
            sample(None, -1),
            {**sample(None, 0), "error": "API failure"},
            {**sample(None, 1), "status": "interrupted"},
        ):
            with self.assertRaises(ValueError):
                rescore_run({"samples": [row]})

    def test_first_answer_uses_same_denominator_and_stops_at_answer(self):
        turns = ["Alice: MESSAGE\n- <A>Sky sailor</A>", "Bob: MESSAGE\n- <A>red</A>"]
        no_answer = ["Alice: MESSAGE\n- <A> </A>"]
        data = [dict(sample("red", 4), transcript=turns), dict(sample(None, 2), transcript=no_answer)]
        result = analyze_first_answers({"samples": data})
        first = result["first_answer_metrics"]
        self.assertEqual(first["num_unanswered"], 1)
        self.assertEqual(first["score"], 50)
        self.assertEqual(first["average_comm_tokens"], 2)
        self.assertEqual(first["eff"], 25000)
        self.assertEqual(result["original_metrics"]["score"], 0)
        self.assertEqual(result["per_sample"][1]["f1_first"], 0)

    def test_duplicate_saved_index_is_an_error(self):
        saved = dict(sample(None, 15), sample_index=0)
        with self.assertRaisesRegex(ValueError, "Duplicate sample_index"):
            rescore_run({"samples": [saved, saved]})

    def test_partial_resume_keeps_sample_order_and_checks_references(self):
        with (
            TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            patch.object(runner, "__file__", str(Path(tmp) / "src" / "runner.py")),
            patch.object(runner, "build_agent"),
            patch.object(runner, "run_conversation_protocol") as play,
        ):
            data = Path(tmp) / "questions.json"
            questions = [question(i) for i in range(8)]
            data.write_text(json.dumps(questions), encoding="utf-8")
            kwargs = dict(
                num_samples=5,
                model_key="stub",
                dataset_path=str(data),
                conversation_style="protocol",
                seed=1,
            )
            play.return_value = (["Alice: MESSAGE\\n- <Q>Hello</Q>"], None)
            runner.main(**kwargs)
            path = next((Path(tmp) / "results").glob("*.json"))
            expected = json.loads(path.read_text(encoding="utf-8"))
            partial = {**expected, "samples": expected["samples"][:2], "num_samples_completed": 2}
            path.write_text(json.dumps(partial), encoding="utf-8")
            runner.main(**kwargs, resume=True)
            self.assertEqual(play.call_count, 8)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), expected)
            questions[partial["samples"][0]["source_index"]]["gold"] = "changed reference"
            data.write_text(json.dumps(questions), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Checkpoint and dataset disagree"):
                runner.main(**kwargs, resume=True)
            self.assertEqual(play.call_count, 8)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), expected)

    def test_offline_rescore_preserves_input_and_refuses_overwrite(self):
        with TemporaryDirectory() as tmp:
            inp = Path(tmp) / "old.json"
            out = Path(tmp) / "new.json"
            original = json.dumps({"samples": [sample(None, 60), sample("sky sailor", 40)]})
            inp.write_text(original, encoding="utf-8")
            cmd = [sys.executable, "-S", "-m", "src.rescore", "--input", str(inp), "--output", str(out)]
            subprocess.run(cmd, check=True, capture_output=True, cwd=Path(__file__).resolve().parents[1])
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["score"], 50)
            self.assertNotEqual(
                subprocess.run(
                    cmd, capture_output=True, cwd=Path(__file__).resolve().parents[1]
                ).returncode,
                0,
            )
            self.assertNotEqual(
                subprocess.run(
                    cmd[:-1] + [str(inp)], capture_output=True, cwd=Path(__file__).resolve().parents[1]
                ).returncode,
                0,
            )
            self.assertEqual(inp.read_text(encoding="utf-8"), original)

    def test_runner_and_resume_rescore_saved_answers(self):
        with (
            TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            patch.object(runner, "__file__", str(Path(tmp) / "src" / "runner.py")),
            patch.object(runner, "build_agent"),
            patch.object(runner, "run_conversation") as play,
        ):
            data = Path(tmp) / "questions.json"
            data.write_text(
                json.dumps([question(i) for i in (1, 2)]),
                encoding="utf-8",
            )
            kwargs = dict(num_samples=-1, model_key="stub", dataset_path=str(data))
            play.side_effect = [(["Alice: Hi <A>Sky sailor</A>"], "Sky sailor"), (["Alice: Hi"], None)]
            runner.main(**kwargs)
            path = next((Path(tmp) / "results").glob("*.json"))
            fresh = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(fresh["score"], 50)
            self.assertEqual(fresh["metrics_version"], METRICS_VERSION)
            self.assertEqual(fresh["num_unanswered"], 1)
            old = json.loads(path.read_text(encoding="utf-8"))
            old["samples"][1]["f1_team"] = None
            old["samples"][0]["f1_team"] = 0.0
            old["score"] = 100
            path.write_text(json.dumps(old), encoding="utf-8")
            runner.main(**kwargs, resume=True)
            self.assertEqual(play.call_count, 2)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), fresh)

    def test_recover_only_missing_rows_after_interruption(self):
        from src.evaluation.results import summarize_files

        with (
            TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            patch.object(runner, "build_agent"),
            patch.object(runner, "run_conversation") as play,
        ):
            data = Path(tmp) / "questions.json"
            questions = [question(i, "blue") for i in range(3)]
            data.write_text(json.dumps(questions), encoding="utf-8")
            kwargs = dict(dataset_path=str(data), output_dir=tmp, model_key="stub")
            play.side_effect = [(["Alice: hi"], None), InterruptedError("intentional stop")]
            with self.assertRaises(InterruptedError):
                runner.main(**kwargs)
            root = Path(tmp) / "results"
            self.assertEqual(len(list(root.rglob("*.row"))), 1)
            with self.assertRaisesRegex(ValueError, "Incomplete checkpoint"):
                summarize_files([root])
            with self.assertRaisesRegex(ValueError, "run settings"):
                runner.main(**kwargs, resume=True, max_rounds=2)
            data.write_text(json.dumps(questions[::-1]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "dataset"):
                runner.main(**kwargs, resume=True)
            data.write_text(json.dumps(questions), encoding="utf-8")
            play.side_effect = [(["Alice: <A>blue</A>"], "blue"), (["Alice: hi"], None)]
            runner.main(**kwargs, resume=True)
            self.assertEqual(play.call_count, 4)
            self.assertFalse(list(root.rglob("*.row")))
            (result,) = summarize_files([root], expected_runs=1)
            self.assertEqual(result["overall"]["instances"], 3)
            self.assertAlmostEqual(result["overall"]["score"], 100 / 3)


if __name__ == "__main__":
    unittest.main()
