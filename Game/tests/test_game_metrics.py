"""Offline tests for the metric contract shared by every adapter."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from framework.evaluation import Ledger, aggregate, api_counts, condition, efficiency, make_record
from framework.evaluation.client import collect_stream
from framework.evaluation.compare import compare
from framework.evaluation.generation import Generation
from framework.evaluation.conditions import CONDITIONS, TASK
from framework.evaluation.results import summarize_files, atomic_json
from framework.evaluation.export import export


def usage(output=7, hidden=2, inputs=11):
    return {
        "prompt_tokens": inputs,
        "completion_tokens": output,
        "total_tokens": inputs + output,
        "completion_tokens_details": {"reasoning_tokens": hidden},
    }


def send(ledger, text="what?", data=None, actor="A", turn=1, pieces=None):
    return ledger.record(
        "message", actor=actor, model="model", turn=turn, text=text, usage=data, pieces=pieces
    )


def row(idx=0, run=0, score=20, tok=4, level="simple", task=TASK, config="memory_gate"):
    book = Ledger()
    if tok != 0:
        i = send(book, data=None if tok is None else usage(tok, 0))
        recipients = ["B", "C", "D", "E"] if task == "scheduling" else ["B"]
        book.deliver(i, recipients, payload="what?")
    return make_record(
        condition(task, config),
        instance=idx,
        run=run,
        model="M",
        score=score,
        dataset="d",
        level=level,
        usage=book.report(),
    )


class TestUsage(unittest.TestCase):
    def test_all_configs_unique_and_resolvable(self):
        self.assertEqual(len(CONDITIONS), 6)
        for c in CONDITIONS:
            self.assertEqual(condition(c.task, c.name), c)
            if c.preset:
                self.assertEqual(condition(TASK, c.preset), c)
        with self.assertRaises(ValueError):
            condition("reasoning", "memory_gate")
        with self.assertRaises(ValueError):
            condition("scheduling", "protocol")

    def test_counts_openai_and_cache(self):
        data = {**usage(), "prompt_tokens_details": {"cached_tokens": 7}}
        self.assertEqual(api_counts(data), dict(input=11, output=7, reasoning=2, visible=5, total=18))
        self.assertEqual(
            api_counts(
                {
                    "input_tokens": 11,
                    "output_tokens": 7,
                    "output_tokens_details": {"reasoning_tokens": 2},
                }
            ),
            api_counts(data),
        )
        self.assertEqual(api_counts(data, visible_only=True)["visible"], 5)

    def test_gemini_candidates_are_already_visible(self):
        data = {
            "promptTokenCount": 10,
            "cachedContentTokenCount": 8,
            "candidatesTokenCount": 8,
            "thoughtsTokenCount": 3,
            "totalTokenCount": 21,
        }
        self.assertEqual(
            api_counts(data, provider="gemini"),
            dict(input=10, output=11, reasoning=3, visible=8, total=21),
        )
        counts = api_counts(
            {"prompt_token_count": 10, "candidates_token_count": 8, "total_token_count": 21},
            provider="gemini",
        )
        self.assertEqual((counts["visible"], counts["output"], counts["reasoning"]), (8, 11, None))

    def test_visible_only_is_explicit(self):
        self.assertIsNone(api_counts({"completion_tokens": 6})["visible"])
        self.assertEqual(api_counts({"completion_tokens": 6}, visible_only=True)["visible"], 6)
        self.assertIsNone(api_counts(usage(1, 2))["visible"])
        self.assertIsNone(api_counts({"prompt_tokens": -1, "completion_tokens": 3})["input"])
        self.assertIsNone(api_counts({"completion_tokens": True})["output"])
        self.assertIsNone(api_counts(None)["total"])

    def test_accepted_broadcast_once(self):
        book = Ledger()
        i = send(book, data=usage())
        book.deliver(i, ["B", "C", "D", "E"], payload="what?")
        book.deliver(i, ["E", "C", "D", "B"], payload="what?")
        self.assertEqual(book.report()["communication"], 5)
        self.assertEqual(len(book.messages), 1)
        with self.assertRaises(ValueError):
            book.deliver(i, ["B"], payload="what?")
        with self.assertRaises(ValueError):
            book.deliver(i, ["A"], payload="what?")
        with self.assertRaises(ValueError):
            book.deliver(i, "ABCD", payload="what?")

    def test_no_send_and_no_api_count(self):
        book = Ledger()
        i = send(book)
        self.assertIsNone(book.deliver(i, [], payload="what?"))
        self.assertEqual(book.report()["communication"], 0)
        book.deliver(i, ["B"], payload="what?")
        self.assertEqual(book.report()["communication"], 2)
        self.assertEqual(book.report()["fallback_messages"], 1)
        self.assertEqual(book.report()["missing_messages"], 0)
        self.assertIsNone(book.report()["end_to_end"]["total"])

    def test_round_and_phase_attribution(self):
        book = Ledger()
        for stage in ("action", "route_send", "route_to", "memory", "message"):
            book.record(stage, model="x", actor="A", turn=1, text="Hi", usage=usage())
        book.deliver(4, ["B"], payload="Hi")
        book.record("route_send", model="x", actor="A", turn=2, text="no", usage=usage())
        result = book.report()
        self.assertEqual(result["message_phase"]["visible"], 4 * 5)
        self.assertEqual(result["communication"], 5)
        self.assertEqual(result["end_to_end"]["total"], 6 * 18)
        self.assertEqual(book.for_turn("A", 2)["call_ids"], [5])
        with self.assertRaises(ValueError):
            book.deliver(1, ["B"], payload="Hi")

    def test_partial_ambiguous_or_rewritten_output(self):
        for output, payload in [("X Hi", "Hi"), ("HiHi", "Hi"), ("Hi", "HI")]:
            book = Ledger()
            i = send(book, output, usage())
            result = book.deliver(i, ["B"], payload=payload)
            self.assertEqual((result["tokens"], result["method"]), (1, "cl100k_base"))

    def test_exact_byte_boundaries_and_truncation(self):
        text = "标签: 猫! ..."
        pieces = ["标签: ".encode(), b"\xe7", b"\x8c\xab", b"!", b" ..."]
        book = Ledger()
        i = send(book, text, usage(7, 2), pieces=pieces)
        self.assertEqual(book.deliver(i, ["B"], payload="猫!")["tokens"], 3)
        book = Ledger()
        i = send(book, text, usage(7, 2), pieces=pieces)
        event = book.deliver(i, ["B"], payload=" 猫!")
        self.assertEqual(event["fallback_reason"], "boundary_inside_token")
        self.assertEqual(event["tokens"], event["fixed_tokens"])
        book = Ledger()
        i = send(book, "abc", usage(3, 0), pieces=[b"a", b"b", b"c"])
        self.assertEqual(book.deliver(i, ["B"], spans=[(0, 1), (2, 3)])["tokens"], 2)

    def test_inconsistent_api_metadata_uses_fixed_count(self):
        book = Ledger()
        i = send(book, "prefix text", usage(10, 0), pieces=[b"prefix ", b"text"])
        event = book.deliver(i, ["B"], payload="text")
        self.assertEqual((event["fallback_reason"], event["tokens"]), ("inconsistent_token_count", 1))
        with self.assertRaises(ValueError):
            book.deliver(i, ["B"], spans=[(1, 5), (4, 8)])

    def test_stream_last_nonempty_usage_only(self):
        chunks = [
            {
                "id": "one",
                "usage": usage(1, 0),
                "choices": [{"delta": {"content": "H"}, "logprobs": {"content": [{"bytes": [72]}]}}],
            },
            {"choices": [{"delta": {"content": "i"}, "logprobs": {"content": [{"bytes": [105]}]}}]},
            {"usage": usage(3, 1), "choices": []},
        ]
        response = collect_stream(chunks)
        book = Ledger()
        call = book.record("message", actor="A", turn=1, model="M", text="Hi", response=response)
        book.deliver(call, ["B"], payload="i")
        result = book.report()
        self.assertEqual(result["end_to_end"]["total"], 14)
        self.assertEqual(result["communication"], 1)
        self.assertEqual(len(result["calls"]), 1)

    def test_retry_costs_only_successful_payload_public(self):
        book = Ledger()
        failed = book.record(
            "message", actor="A", turn=1, model="M", text="wrong", status="malformed", usage=usage()
        )
        ok = book.record(
            "message",
            actor="A",
            turn=1,
            model="M",
            text="valid",
            attempt=2,
            response=SimpleNamespace(id="abc", usage=SimpleNamespace(**usage())),
        )
        with self.assertRaises(ValueError):
            book.deliver(failed, ["B"], payload="wrong")
        book.deliver(ok, ["B"], payload="valid")
        report = book.report()
        self.assertEqual((report["communication"], report["end_to_end"]["total"]), (5, 36))
        self.assertNotIn("wrong", json.dumps(report))
        self.assertNotIn("valid", json.dumps(report))


class TestResults(unittest.TestCase):
    def test_repeats_then_equal_instances(self):
        rows = [row(0, 1, 100, 4), row(0, 2, 80, 8), row(1, 1, 0, 2, "complex")]
        report = aggregate(rows)
        self.assertEqual(report["overall"]["score"], 45)
        self.assertEqual(report["overall"]["tok"], 4)
        self.assertEqual(report["overall"]["eff"], 11250)
        self.assertEqual(report["by_level"]["simple"]["score"], 90)
        with self.assertRaises(ValueError):
            aggregate(rows, expected_runs=2)

    def test_no_communication_fallback_and_macro_scores(self):
        self.assertIsNone(efficiency(50, 0))
        self.assertIsNone(efficiency(50, None))
        self.assertEqual(efficiency(0, 500), 0)
        silent = aggregate([row(tok=0)])["overall"]
        self.assertEqual((silent["tok"], silent["tok_fixed"]), (0, 0))
        self.assertIsNone(silent["eff"])
        self.assertIsNone(silent["eff_fixed"])
        report = aggregate([row(), row(1, tok=None), row(2, score=80)])["overall"]
        self.assertEqual(report["score"], 40)
        self.assertAlmostEqual(report["tok"], 10 / 3)
        self.assertEqual(report["tok_fixed"], 2)
        self.assertEqual(report["runs_with_known_tok"], 3)
        self.assertEqual((report["api_messages"], report["fallback_messages"]), (2, 1))
        self.assertIsNone(report["end_to_end"]["total"])

    def test_duplicates_and_mixed_versions_fail(self):
        r = row()
        with self.assertRaises(ValueError):
            aggregate([r, r])
        for key, value in [("dataset", "other"), ("model", "q"), ("settings", {"rounds": 21})]:
            with self.assertRaises(ValueError):
                aggregate([r, {**row(1), key: value}])
        for key in ("reference_score", "instance_sha256"):
            other = row(run=1)
            other["metadata"][key] = 1
            with self.assertRaises(ValueError):
                aggregate([r, other])

    def test_raw_usage_and_attribution_are_checked_even_if_totals_were_updated(self):
        from framework.evaluation.usage import usage_report

        sample = row()
        usage = sample["usage"]
        usage["calls"][0]["raw_usage"]["prompt_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "raw API usage"):
            aggregate([sample])
        sample = row()
        u = sample["usage"]
        u["messages"][0]["tokens"] -= 1
        sample["usage"] = usage_report(u["calls"], u["messages"])
        with self.assertRaisesRegex(ValueError, "Full message cost"):
            aggregate([sample])

    def test_corrupt_ledger_is_not_summed(self):
        r = row()
        for key in ("message_count", "communication", "missing_messages"):
            copy = deepcopy(r)
            copy["usage"][key] += 1
            with self.assertRaises(ValueError):
                aggregate([copy])
        for key, value in [("turn", 9), ("actor", "Q"), ("recipients", ["B", "B"])]:
            copy = deepcopy(r)
            copy["usage"]["messages"][0][key] = value
            with self.assertRaises(ValueError):
                aggregate([copy])

    def test_native_results_and_csv(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            atomic_json(root / "benchmark_x.json", row())
            self.assertEqual(summarize_files([root])[0], aggregate([row()]))
            export(TASK, [root], root / "summary.csv", root / "details.csv")
            self.assertIn("end_to_end_total", (root / "summary.csv").read_text())
            atomic_json(root / "meta.json", {"token_usage": {}})
            with self.assertRaises(ValueError):
                summarize_files([root])

    def test_partial_checkpoints_block_aggregation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "run_asymmetric_agents_results_x.json"
            atomic_json(path, {"num_samples_completed": 0, "num_samples_actual": 2, "samples": []})
            with self.assertRaisesRegex(ValueError, "Incomplete checkpoint"):
                summarize_files([path])


class TestComparison(unittest.TestCase):
    def setUp(self):
        self.before = [
            row(config="memory_random", score=20, tok=4),
            row(idx=1, config="memory_random", score=10, tok=6),
        ]
        self.after = [
            row(config="memory_gate", score=0, tok=2),
            row(idx=1, config="memory_gate", score=80, tok=6),
        ]
        for item in self.before + self.after:
            item["settings"] = {"generation": Generation.resolve("M").describe(), "rounds": 10}

    def test_matched_aggregate_and_changed_mechanism(self):
        results = compare(self.before, self.after[::-1], expected_runs=1)
        self.assertEqual(results["mechanism"], "routing")
        self.assertEqual(results["delta"]["score"], 25)
        self.assertEqual(results["delta"]["tok"], -1)
        self.assertEqual(results["delta"]["eff"], 1000 * (40 / 4 - 15 / 5))
        self.assertEqual(results["instance_outcomes"], dict(improved=1, declined=1, tied=0))

    def test_unmatched_inputs_cannot_be_silently_dropped(self):
        for field, value in (("instance_id", "extra"), ("level", "other"), ("run_id", "retry")):
            wrong = deepcopy(self.after)
            wrong[0][field] = value
            with self.assertRaises(ValueError):
                compare(self.before, wrong)
        for key in (
            "reference_score",
            "view_size",
            "instance_sha256",
            "question_group",
            "source_index",
            "window_count",
        ):
            wrong = deepcopy(self.after)
            wrong[0]["metadata"][key] = "other"
            with self.assertRaises(ValueError):
                compare(self.before, wrong)
        with self.assertRaises(ValueError):
            compare(self.before, self.after[:1])
        with self.assertRaises(ValueError):
            compare(self.before, self.after, expected_runs=2)
        with self.assertRaises(ValueError):
            compare(self.before, self.before)

    def test_unmatched_settings_cannot_be_pooled(self):
        for field, value in (("dataset", "other"), ("model", "q"), ("settings", {"rounds": 20})):
            with self.assertRaises(ValueError):
                compare(self.before, [{**r, field: value} for r in self.after])
        wrong = deepcopy(self.after)
        for r in wrong:
            r["settings"]["generation"]["temperature"] = 0.7
        with self.assertRaisesRegex(ValueError, "controls"):
            compare(self.before, wrong)

    def test_fallback_preserves_score_difference(self):
        other = row(config="memory_gate", score=50, tok=None)
        other["settings"] = deepcopy(self.after[0]["settings"])
        delta = compare(self.before, [other, self.after[1]])["delta"]
        self.assertEqual(delta["score"], 50)
        self.assertEqual(delta["tok"], -1)
        self.assertEqual(delta["eff"], 1000 * (65 / 4 - 15 / 5))
        self.assertEqual(delta["tok_fixed"], 0)
        self.assertEqual(delta["eff_fixed"], 25000)
        self.assertIsNone(delta["end_to_end_total"])


class TestGeneration(unittest.TestCase):
    def test_defaults_omissions_and_request_keys(self):
        self.assertEqual(
            Generation.resolve("M").request("M"), dict(temperature=0.0, top_p=1.0, max_tokens=4096)
        )
        for name in ("gpt-5-nano", "gateway/gpt-6.1-sol"):
            self.assertEqual(Generation.resolve(name).request(name), dict(max_completion_tokens=4096))
            override = Generation.resolve(
                name, temperature=0.3, top_p=0.8, max_tokens=1024, model_seed=17
            )
            self.assertEqual(
                override.request(name),
                dict(temperature=0.3, top_p=0.8, max_completion_tokens=1024, seed=17),
            )
        self.assertEqual(
            Generation.resolve(
                "M", temperature="provider", top_p="provider", max_tokens="provider"
            ).request("M"),
            {},
        )
        self.assertEqual(
            Generation.resolve("G").request("G", native_gemini=True),
            dict(temperature=0.0, top_p=1.0, max_output_tokens=4096),
        )

    def test_invalid_values(self):
        for key, bad in (
            ("temperature", "-.1"),
            ("temperature", "nan"),
            ("temperature", "inf"),
            ("max_tokens", "0"),
            ("max_tokens", "1.2"),
            ("top_p", 2),
            ("model_seed", "yes"),
        ):
            with self.assertRaises(ValueError):
                Generation.resolve("M", **{key: bad})

    def test_protocol_and_routing_cannot_change_together(self):
        other = row(config="memory_gate_protocol")
        base = row(config="memory_random")
        with self.assertRaisesRegex(ValueError, "one mechanism"):
            compare([base], [other])

    def test_opening_a_free_channel_is_one_routing_change(self):
        from masbench.mechanisms import build_effective_config

        def observation(config, tok):
            r = row(config=config, tok=tok)
            r["settings"] = {
                "generation": Generation.resolve("M").describe(),
                "messages": r["condition"]["routing"] != "off",
                "effective": build_effective_config(r["condition"]["preset"]),
            }
            return [r]

        silent = observation("memory", 0)
        for name in ("memory_gate", "memory_random"):
            active = observation(name, 4)
            result = compare(silent, active)
            self.assertEqual(result["mechanism"], "routing")
            self.assertEqual(result["delta"]["tok"], 4)
            self.assertIsNone(result["delta"]["eff"])
            self.assertEqual(compare(active, silent)["delta"]["tok"], -4)
            with self.assertRaisesRegex(ValueError, "one mechanism"):
                compare(silent, observation(name + "_protocol", 4))
            with self.assertRaisesRegex(ValueError, "one mechanism"):
                compare(observation("base", 0), active)
            active[0]["settings"]["effective"]["memory"]["kb_ttl_rounds"] += 1
            with self.assertRaisesRegex(ValueError, "controls"):
                compare(silent, active)

    def test_routing_keeps_memory_and_protocol_controls_fixed(self):
        from masbench.mechanisms import build_effective_config

        before = row(config="memory_random")
        after = row(config="memory_gate")
        for entry in (before, after):
            entry["settings"] = {
                "generation": Generation.resolve("M").describe(),
                "effective": build_effective_config(entry["condition"]["preset"]),
            }
        self.assertEqual(compare([before], [after])["mechanism"], "routing")
        for area, key in (("memory", "kb_ttl_rounds"), ("protocol", "max_items_in_message")):
            altered = deepcopy(after)
            altered["settings"]["effective"][area][key] += 1
            with self.assertRaisesRegex(ValueError, "controls"):
                compare([before], [altered])


if __name__ == "__main__":
    unittest.main()
