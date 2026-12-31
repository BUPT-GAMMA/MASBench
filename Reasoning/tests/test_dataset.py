"""Check every released private view, ID, reference and split, without model calls."""

import json
from collections import Counter
from unittest import TestCase

from src.datasets import DATA_DIR, SPLITS, VERSION, split_path, verify_release, verify_version
from src.data_loader import ReasoningDataset
from src.datasets import check_rows
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


class TestDataset(TestCase):
    def test_release(self):
        manifest = verify_release()
        self.assertEqual((manifest["instances"], manifest["question_groups"]), (300, 300))
        self.assertEqual(SPLITS, ("test",))
        self.assertEqual(set(manifest["files"]), {"test.json"})
        path = split_path()
        meta = manifest["files"][path.name]
        self.assertEqual(verify_version(path), (VERSION, meta["sha256"]))
        self.assertEqual((meta["instances"], meta["question_groups"]), (300, 300))
        self.assertEqual(meta["grouping_bases"], {"formula": 300})
        self.assertEqual(meta["levels"], {"hard": 300})
        self.assertEqual(meta["evaluation_groups"], {"Simple": 200, "Complex": 100})
        self.assertEqual(sum(meta["domains"].values()), 300)
        self.assertEqual(sum(meta["source_splits"].values()), 300)
        rows = json.loads(path.read_bytes())
        self.assertEqual(len({r["source_item_id"] for r in rows}), 300)
        self.assertEqual(Counter(r["grouping_basis"] for r in rows), meta["grouping_bases"])
        self.assertEqual(len({r["gold"] for r in rows}), 300)
        self.assertEqual(len({json.dumps(r[k]) for r in rows for k in ("context_a", "context_b")}), 600)

    def test_reader_preserves_both_inputs_and_every_reference(self):
        def private_view(block):
            return "\n\n".join(
                "\n".join(
                    ["Article: " + title] + ["Sentence: " + t.strip() for t in sentences if t.strip()]
                )
                for title, sentences in block
            )

        for split in SPLITS:
            path = DATA_DIR / (split + ".json")
            loader = ReasoningDataset(path)
            records = json.loads(path.read_bytes())
            self.assertEqual(len(records), len(loader))
            for i, r in enumerate(records):
                sample = loader.sample(i)
                self.assertEqual(sample.item_id, r["item_id"])
                self.assertEqual(sample.source_item_id, r["source_item_id"])
                self.assertEqual(sample.evaluation_group, r["evaluation_group"])
                self.assertEqual(sample.grouping_basis, r["grouping_basis"])
                self.assertEqual(sample.benchmark_level, r["evaluation_group"].lower())
                self.assertEqual(sample.context_first, private_view(r["context_a"]))
                self.assertEqual(sample.context_second, private_view(r["context_b"]))
                self.assertEqual(
                    (sample.question, sample.answer, sample.level),
                    (r["question"], r["gold"], r["level"]),
                )

    def test_default_is_release_test(self):
        data = ReasoningDataset()
        self.assertEqual(split_path(), DATA_DIR / "test.json")
        self.assertEqual(len(data), 300)
        self.assertEqual(data.metadata["split"], "test")
        for invalid in ("../test", "paper", "dev", "", "train", "validation"):
            with self.assertRaises(ValueError):
                split_path(invalid)
        for invalid in (-1, 300, True):
            with self.assertRaises(IndexError):
                data.sample(invalid)

    def test_example_inputs_are_private(self):
        dataset = ReasoningDataset()
        for index, name, group, alice, bob in [
            (
                99,
                "test-0099-a794d2a18fb9",
                "Simple",
                ("Field-File Scope", "Talven Comfort Audit"),
                ("Trial Register BR-6", "Workshop Coupon Record"),
            ),
            (
                254,
                "test-0254-c85bd8217beb",
                "Complex",
                ("Mireva–Tarnel Agreement", "Cairnstep Booking"),
                ("Bracken Shelf Notice", "Orvane Elevation"),
            ),
        ]:
            sample = dataset.sample(index)
            self.assertEqual(
                (sample.item_id, sample.evaluation_group, sample.level), (name, group, "hard")
            )
            for term in alice:
                self.assertIn(term, sample.context_first)
                self.assertNotIn(term, sample.context_second)
            for term in bob:
                self.assertIn(term, sample.context_second)
                self.assertNotIn(term, sample.context_first)
            self.assertNotIn(sample.answer, sample.context_first + sample.context_second)

    def test_external_inputs_allow_an_independent_group_or_a_plain_source_level(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "samples.json"
            row = json.loads(split_path().read_bytes())[0]
            for key in ("grouping_basis", "source_item_id", "evaluation_group", "difficulty"):
                row.pop(key)
            file.write_text(json.dumps([row]))
            self.assertEqual(ReasoningDataset(file).sample(0).benchmark_level, "complex")
            row["evaluation_group"] = "Simple"
            file.write_text(json.dumps([row]))
            item = ReasoningDataset(file).sample(0)
            self.assertEqual((item.level, item.benchmark_level), ("hard", "simple"))

    def test_reject_group_mix_even_when_manifest_matches_file(self):
        from hashlib import sha256

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = json.loads(split_path().read_bytes())
            # Moving the boundary keeps the score order but changes the group sizes.
            top_simple = max(
                (r for r in rows if r["evaluation_group"] == "Simple"),
                key=lambda r: r["difficulty"]["D"],
            )
            top_simple["evaluation_group"] = "Complex"
            data = json.dumps(rows).encode()
            (root / "test.json").write_bytes(data)
            meta = json.loads((DATA_DIR / "manifest.json").read_bytes())
            result, _, _ = check_rows(rows, "test")
            meta["files"]["test.json"] = dict(result, sha256=sha256(data).hexdigest())
            (root / "manifest.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "200 Simple"):
                verify_release(root)

    def test_reject_swapped_labels_despite_identical_totals(self):
        rows = json.loads(split_path().read_bytes())
        a, b = rows[:2]
        self.assertNotEqual(a["evaluation_group"], b["evaluation_group"])
        a["evaluation_group"], b["evaluation_group"] = b["evaluation_group"], a["evaluation_group"]
        with self.assertRaisesRegex(ValueError, "do not separate"):
            check_rows(rows, "test")

    def test_reject_bad_support_and_incorrect_formula(self):
        first = json.loads(split_path().read_bytes())[0]
        annotation = first["difficulty"]
        labels = annotation["support"]
        for change in [
            dict(support=labels + [labels[0]]),
            dict(support=["A200.1"] + labels[1:]),
            dict(support=[p for p in labels if p.startswith("A")]),
            dict(support=[]),
            dict(N_f=annotation["N_f"] + 1),
            dict(L_c=annotation["L_c"] - 1),
            dict(L_a=annotation["L_a"] + 1),
            dict(D=annotation["D"] + 0.002),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_rows([dict(first, difficulty={**annotation, **change})], "test")

    def test_reproduce_scores_from_question_text_and_annotations(self):
        rows = json.loads(split_path().read_bytes())
        values = {"Simple": [], "Complex": []}
        for r in rows:
            meta = r["difficulty"]
            context = " ".join(
                s for k in ("context_a", "context_b") for _, texts in r[k] for s in texts
            )
            score = 10 * len(set(meta["support"])) + len(context.split()) / 500 + len(r["gold"].split()) / 5
            self.assertAlmostEqual(score, meta["D"], places=9)
            values[r["evaluation_group"]].append(meta["D"])
        self.assertEqual(max(values["Simple"]), 116.180)
        self.assertEqual(min(values["Complex"]), 176.038)

    def test_invalid_views_rows_and_same_inputs_fail(self):
        first, second = json.loads(split_path().read_bytes())[:2]
        for changed in [
            dict(gold=""),
            dict(context_a=first["context_b"]),
            dict(context_b=[]),
            dict(context_b=[["X", [" "]]]),
            dict(row_index=1),
            dict(split="train"),
            dict(item_id="other"),
            dict(question_group=None),
            dict(level="easy"),
            dict(source_item_id=second["source_item_id"]),
            dict(evaluation_group=None),
            dict(evaluation_group="hard"),
            dict(difficulty=None),
            dict(grouping_basis="chain"),
            dict(grouping_basis=None),
        ]:
            with self.subTest(changed=list(changed)), self.assertRaises(ValueError):
                check_rows([{**first, **changed}], "test")
        duplicate = {**first, "row_index": 1, "item_id": second["item_id"]}
        with self.assertRaisesRegex(ValueError, "duplicate question"):
            check_rows([first, duplicate], "test")

    def test_duplicate_text_groups_and_swapped_evidence(self):
        a, b = json.loads(split_path().read_bytes())[:2]
        for change, word in [
            (dict(question="  " + a["question"].upper() + "!!"), "duplicate question"),
            (dict(question_group=a["question_group"]), "group"),
            (dict(context_a=a["context_b"], context_b=a["context_a"]), "duplicate evidence"),
        ]:
            with self.subTest(word=word), self.assertRaisesRegex(ValueError, word):
                check_rows([a, {**b, **change}], "test")

    def test_extra_split_is_not_part_of_distribution(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("manifest.json", "test.json"):
                (root / name).write_bytes((DATA_DIR / name).read_bytes())
            (root / "train.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "unexpected JSON"):
                verify_release(root)

    def test_file_digest_and_external_inputs(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "test.json"
            path.write_bytes(split_path().read_bytes() + b" ")
            self.assertEqual(verify_version(path)[0], "external")
            (folder / "manifest.json").write_bytes((DATA_DIR / "manifest.json").read_bytes())
            with patch("src.datasets.DATA_DIR", folder), self.assertRaisesRegex(ValueError, "manifest"):
                ReasoningDataset(path)
            path.write_text('[{"question": "x", "answer": "y"}]')
            with self.assertRaises(ValueError):
                ReasoningDataset(path)
