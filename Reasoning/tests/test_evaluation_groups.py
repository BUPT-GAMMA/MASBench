"""Verify grouping and the exact information boundary with local replies only."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO

from src.data_loader import ReasoningDataset
from src.evaluation import condition
from src.evaluation.results import aggregate
from src.evaluation.generation import Generation
from src.framework import ReasoningFramework
from src.metrics import rescore_run, normalize_answer, cal_f1_score
from src import run_asymmetric_agents as runner


class LocalAgent:
    def __init__(self, name, **kwargs):
        self.name = name

    def init_system_prompt(self, template, values):
        self.fields = values


class EvaluationGroupTests(TestCase):
    def test_full_file_both_summaries_use_groups_and_no_metadata_enters_a_prompt(self):
        data = ReasoningDataset()
        settings = {"generation": Generation.resolve("fixture").describe(), "max_rounds": 10}
        framework = ReasoningFramework(
            condition("reasoning", "protocol"),
            "fixture",
            "fixture",
            settings,
            data.metadata["sha256"],
            data.metadata["version"],
            "0",
        )
        rows = []
        for index in range(len(data)):
            sample = data.sample(index)

            def empty_dialogue(agents, **kwargs):
                for agent, context in zip(agents, (sample.context_first, sample.context_second)):
                    self.assertEqual(set(agent.fields), {"name", "partner", "question", "information"})
                    self.assertEqual(agent.fields["information"], context)
                    self.assertEqual(agent.fields["question"], sample.question)
                return [], None

            row = framework.evaluate(sample, index, index, LocalAgent, dialogue=empty_dialogue)
            self.assertEqual(row["level"], "hard")
            self.assertEqual(row["benchmark"]["metadata"]["source_level"], "hard")
            self.assertEqual(row["benchmark"]["level"], row["evaluation_group"].lower())
            rows.append(row)

        task = rescore_run({"samples": rows})["metrics_by_level"]
        shared = aggregate([r["benchmark"] for r in rows], expected_runs=1)["by_level"]
        self.assertEqual(
            {k: v["num_samples_completed"] for k, v in task.items()}, {"Simple": 200, "Complex": 100}
        )
        self.assertEqual(
            {k: v["instances"] for k, v in shared.items()}, {"simple": 200, "complex": 100}
        )

    def test_illustrative_f1_counts_conserve_decimals_as_word_parts(self):
        reference = ReasoningDataset().sample(99).answer
        first = reference.split(". ", 1)[0] + "."
        self.assertTrue(first.endswith("4.8 dB(A) reduction."))
        self.assertEqual(
            (len(normalize_answer(first).split()), len(normalize_answer(reference).split())), (26, 62)
        )
        self.assertAlmostEqual(cal_f1_score(reference, first), 52 / 88)

    def test_resume_rejects_changed_group(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), patch.object(
            runner, "build_agent", LocalAgent
        ), patch.object(runner, "run_conversation", return_value=([], None)) as play:
            args = dict(instance=0, output_dir=tmp, model_key="fixture")
            runner.main(**args)
            path = next((Path(tmp) / "results").glob("*.json"))
            saved = json.loads(path.read_bytes())
            self.assertEqual(saved["samples"][0]["evaluation_group"], "Simple")
            for key in ("evaluation_group", "level", "grouping_basis", "source_level"):
                record = json.loads(json.dumps(saved))
                sample = record["samples"][0]
                if key == "level":
                    sample["benchmark"]["level"] = "complex"
                elif key == "source_level":
                    sample["benchmark"]["metadata"][key] = "easy"
                else:
                    sample[key] = "Complex" if key == "evaluation_group" else "calculation"
                path.write_text(json.dumps(record))
                with self.assertRaisesRegex(ValueError, "Checkpoint"):
                    runner.main(**args, resume=True)
            self.assertEqual(play.call_count, 1)
