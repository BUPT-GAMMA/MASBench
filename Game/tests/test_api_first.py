"""Provider attribution, fixed encoding and provenance. No model calls."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from framework.evaluation import Ledger, aggregate, atomic_json
from framework.evaluation.client import collect_stream
from framework.evaluation.compare import compare
from framework.evaluation.conditions import TASK
from framework.evaluation.export import export
from framework.evaluation.results import summarize_files
from framework.evaluation.usage import ENCODING, LEGACY_VERSION, VERSION, fixed_length, usage_report
from test_game_metrics import row, send, usage

BODY = "The meeting is at 10:30."


class TestApiFirst(unittest.TestCase):
    def single(self, body=BODY, text=None, data=None, **kwargs):
        book = Ledger()
        i = book.record(
            "message", actor="A", model="model", turn=1, text=text or body, usage=data, **kwargs
        )
        targets = ["B", "C", "D", "E"] if TASK == "scheduling" else ["B"]
        item = book.deliver(i, targets, payload=body)
        self.assertEqual(book.deliver(i, targets[::-1], payload=body), item)
        report = book.report()
        self.assertEqual(report["api_messages"] + report["fallback_messages"], 1)
        self.assertEqual(report["fixed_communication"], fixed_length(body))
        self.assertEqual(report["communication"], item["tokens"])
        example = row()
        example["usage"] = report
        aggregate([example])
        return item, report

    def test_whole_visible_output_takes_precedence(self):
        item, report = self.single(data=usage(12, 5))
        self.assertEqual((item["tokens"], item["fixed_tokens"]), (7, 9))
        self.assertEqual(item["method"], "full_visible_output")
        self.assertIsNone(item["fallback_reason"])
        self.assertEqual(report["end_to_end"]["total"], 23)
        self.assertEqual(report["api_messages"], 1)
        item, _ = self.single(data={"completion_tokens": 7}, visible_only=True)
        self.assertEqual(item["tokens"], 7)

    def test_native_gemini_and_openai_share_a_fixed_control(self):
        item, report = self.single(
            provider="gemini",
            data={
                "promptTokenCount": 10,
                "candidatesTokenCount": 8,
                "thoughtsTokenCount": 3,
                "totalTokenCount": 21,
            },
        )
        self.assertEqual((item["tokens"], item["fixed_tokens"]), (8, 9))
        self.assertEqual(report["end_to_end"]["total"], 21)
        item, _ = self.single(data=usage(12, 5))
        self.assertEqual((item["tokens"], item["fixed_tokens"]), (7, 9))

    def test_absent_and_uncertain_usage(self):
        for data in (None, {"completion_tokens": 8}, {"total_tokens": 15}, {}):
            item, report = self.single(data=data)
            self.assertEqual((item["tokens"], item["method"]), (9, ENCODING))
            self.assertEqual(item["fallback_reason"], "no_visible_count")
            self.assertEqual(report["fallback_messages"], 1)
            self.assertEqual(report["end_to_end"]["total"], (data or {}).get("total_tokens"))
        _, report = self.single(text="MSG: " + BODY, data=usage(3, 0))
        self.assertEqual(report["communication"], 9)
        self.assertEqual(report["message_phase"]["visible"], 3)
        self.assertEqual(report["end_to_end"]["total"], 14)

    def test_same_body_different_boundaries(self):
        for pieces, value, why in (
            ([b"MSG", b": ", b"He", b"y"], 2, None),
            ([b"MSG", b":", b" Hey"], 1, "boundary_inside_token"),
            ([b"MSG: ", b"no"], 1, "unmatched_token_bytes"),
            ([b"MSG: ", b"", b"Hey"], 1, "unmatched_token_bytes"),
        ):
            item, _ = self.single("Hey", "MSG: Hey", usage(len(pieces), 0), pieces=pieces)
            self.assertEqual((item["tokens"], item["fixed_tokens"]), (value, 1))
            self.assertEqual(item["fallback_reason"], why)

    def test_ambiguous_payload_and_rewritten_body(self):
        book = Ledger()
        i = send(book, "HeyHey", usage(2, 0), pieces=[b"Hey", b"Hey"])
        item = book.deliver(i, ["B"], payload="Hey")
        self.assertEqual(item["fallback_reason"], "rewritten_or_ambiguous")
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            book.deliver(i, ["B"], payload="New")
        book = Ledger()
        i = send(book, "X", usage(2, 0))
        item = book.deliver(i, ["B"], spans=[(0, 1)], sent_body=BODY)
        self.assertEqual((item["tokens"], item["spans"]), (9, None))
        self.assertEqual(item["fallback_reason"], "rewritten_or_ambiguous")

    def test_holes_in_message_do_not_split_fixed_encoding(self):
        book = Ledger()
        i = send(book, "H<A>answer</A>ey", usage(10, 0))
        item = book.deliver(i, ["B"], spans=[(0, 1), (14, 16)])
        self.assertEqual(item["tokens"], fixed_length("Hey"))
        self.assertEqual(item["fallback_reason"], "no_token_boundaries")
        i = send(book, "   ", usage(), turn=2)
        self.assertIsNone(book.deliver(i, ["B"], payload="   "))
        self.assertEqual(book.report()["message_count"], 1)

    def test_special_token_strings_and_unicode_are_literal(self):
        item, _ = self.single("<|endoftext|>")
        self.assertEqual(item["tokens"], 7)
        for body in ("地址在楼下 🛒", "猫\tcat\n", "  Hey  ", '{"v": [1, 0]}'):
            item, _ = self.single(body)
            self.assertEqual(item["method"], ENCODING)
            self.assertEqual(item["tokens"], fixed_length(body))

    def test_multicandidate_and_inconsistent_metadata(self):
        for provider, key, data in (
            ("openai", "choices", usage(5, 2)),
            ("gemini", "candidates", {"candidates_token_count": 3}),
        ):
            item, _ = self.single("Hey", provider=provider, data=data, response={key: [{}, {}]})
            self.assertEqual((item["tokens"], item["fallback_reason"]), (1, "multiple_candidates"))
        for data in (
            {**usage(), "total_tokens": 1},
            {**usage(), "reasoning_tokens": 4},
            {"completion_tokens": 5, "reasoning_tokens": 2, "total_tokens": 1},
            {"completion_tokens": 5, "output_tokens": 8, "reasoning_tokens": 2},
        ):
            item, _ = self.single("Hey", data=data)
            self.assertEqual((item["tokens"], item["fallback_reason"]), (1, "inconsistent_usage"))

    def test_compatible_gateways_may_split_details_across_aliases(self):
        data = dict(
            completion_tokens=5,
            completion_tokens_details={"audio_tokens": 0},
            output_tokens_details={"reasoning_tokens": 2},
        )
        item, report = self.single("Hey", data=data)
        self.assertEqual((item["tokens"], item["method"]), (3, "full_visible_output"))
        self.assertEqual(report["end_to_end"]["reasoning"], 2)
        for key in ("audio_tokens", "rejected_prediction_tokens"):
            data = {**usage(5, 2), "output_tokens_details": {key: 1}}
            item, _ = self.single("Hey", data=data)
            self.assertEqual((item["tokens"], item["method"]), (1, ENCODING))

    def test_stream_usage_and_choice_identity(self):
        for empty in ({}, {"total_tokens": None}, None):
            response = collect_stream(
                [
                    {"usage": usage(), "choices": [{"index": 0, "delta": {"content": BODY}}]},
                    {"usage": empty, "choices": []},
                ]
            )
            self.assertEqual(response["usage"], usage())
        self.assertEqual(
            collect_stream([{"usage": {"total_tokens": 0}}])["usage"]["total_tokens"], 0
        )
        with self.assertRaisesRegex(ValueError, "one completion"):
            collect_stream([{"choices": [{"index": 0}]}, {"choices": [{"index": 1}]}])

    def test_totals_and_provenance_in_exports(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            atomic_json(root / "benchmark_rows.json", [row(), row(1, tok=None)])
            export(TASK, [root], root / "summary.csv", root / "rows.csv")
            with (root / "summary.csv").open() as f:
                summary = next(csv.DictReader(f))
            self.assertEqual(summary["accounting"], VERSION)
            self.assertEqual(summary["fixed_encoding"], ENCODING)
            self.assertEqual(float(summary["tok"]), 3)
            self.assertEqual(float(summary["tok_fixed"]), 2)
            self.assertEqual(float(summary["eff_fixed"]), 10000)
            self.assertEqual((summary["api_messages"], summary["fallback_messages"]), ("1", "1"))
            self.assertEqual(summary["end_to_end_total"], "")
            with (root / "rows.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([int(r["tok_fixed"]) for r in rows], [2, 2])
            self.assertEqual([int(r["tok"]) for r in rows], [4, 2])

    def test_malformed_events_cannot_be_pooled(self):
        for key, value in (
            ("fallback_reason", "unknown"),
            ("method", "fake"),
            ("fixed_tokens", -1),
            ("tokens", 5),
            ("spans", None),
            ("spans", [[-1, 3]]),
            ("spans", []),
        ):
            record = row(tok=None)
            u = record["usage"]
            u["messages"][0][key] = value
            record["usage"] = usage_report(u["calls"], u["messages"])
            with self.assertRaises(ValueError):
                aggregate([record])

    def test_full_output_requires_complete_source_spans(self):
        for spans in ([[123, 789]], [[0, 2]], [[0, 1], [2, 5]]):
            record = row()
            record["usage"]["messages"][0]["spans"] = spans
            with self.assertRaises(ValueError):
                aggregate([record])

    def test_read_old_counts_without_converting_or_pooling(self):
        old = row(tok=None)
        u = old["usage"]
        m = u["messages"][0]
        m.pop("fixed_tokens")
        m["method"] = m.pop("fallback_reason")
        m["tokens"] = None
        u["calls"][0].pop("output_chars")
        old["usage"] = usage_report(u["calls"], [m], version=LEGACY_VERSION)
        result = aggregate([old])["overall"]
        self.assertIsNone(result["tok"])
        self.assertIsNone(result["tok_fixed"])
        self.assertEqual(result["missing_messages"], 1)
        with self.assertRaisesRegex(ValueError, "accounting"):
            aggregate([old, row(1)])
        with self.assertRaisesRegex(ValueError, "accounting"):
            compare([old], [row()])
        with TemporaryDirectory() as folder:
            atomic_json(Path(folder) / "benchmark_rows.json", [old, row(1)])
            self.assertEqual(len(summarize_files([folder])), 2)


class TestTaskDelivery(unittest.IsolatedAsyncioTestCase):
    async def test_same_sent_body_with_or_without_api_usage(self):
        from unittest.mock import patch

        for direct in (True, False):
            data = usage(12, 5) if direct else None
            from test_message_delivery import FixedReply, MessageDelivery

            async def scripted(brain, prompt, **kwargs):
                if prompt.endswith("SEND: yes|no"):
                    return "SEND: yes"
                if prompt.endswith("TO: <one of the candidates>"):
                    return "TO: Bob"
                brain.last_message_call = brain.ledger.record(
                    "message", actor="Alice", model="mock", turn=4, text=BODY, usage=data
                )
                return BODY

            with patch.object(FixedReply, "generate", scripted):
                _, sent, _, report = await MessageDelivery().compose(False, False, BODY)
            self.assertEqual(sent[0]["message_parts"]["llm_generated_text"], BODY)
            self.assertEqual(len(report["messages"]), 1)
            self.assertEqual(report["messages"][0]["recipients"], ["Bob"])
            n = len(report["messages"])
            for message in report["messages"]:
                self.assertEqual(message["tokens"], 7 if direct else 9)
                self.assertEqual(message["fixed_tokens"], 9)
                self.assertEqual(message["method"], "full_visible_output" if direct else ENCODING)
            self.assertEqual(report["communication"], n * (7 if direct else 9))
            self.assertEqual(report["fixed_communication"], n * 9)
            self.assertEqual(
                report["end_to_end"]["total"], len(report["calls"]) * 23 if direct else None
            )

    def test_multiple_providers_and_token_options(self):
        from unittest.mock import patch
        from masbench.measurement import settings

        meta = dict(
            mechanism_effective_config={},
            max_round=10,
            messages_enabled=True,
            generation={},
            explicit_interaction=False,
            auto_clamp=False,
        )
        with patch("masbench.measurement.text_options", return_value={"logprobs": True}):
            self.assertFalse(settings(dict(meta, provider="GEMINI"))["logprobs"])
            providers = ["OPENAI", "gemini"]
            self.assertEqual(settings(dict(meta, provider=providers))["logprobs"], [True, False])


if __name__ == "__main__":
    unittest.main()
