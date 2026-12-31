"""Public payload, stopping, private context and data-version checks."""

import unittest

from src.agents import BaseAgent
from src.conversation import public_parts, run_conversation, run_conversation_protocol
from src.evaluation import Ledger


class TestLocalConfiguration(unittest.TestCase):
    def test_lookup_uses_task_folder_and_keeps_exported_settings(self):
        import os
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import api_key_loader

        with TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            root = Path(tmp)
            task = root / "renamed"
            task.mkdir()
            (task / ".env").write_text("LOCAL_TEST=task\nEXPORTED_TEST=task\n")
            (root / ".env").write_text("LOCAL_TEST=caller\nEXPORTED_TEST=caller\n")
            os.environ["EXPORTED_TEST"] = "shell"
            with patch.object(api_key_loader, "__file__", str(task / "api_key_loader.py")):
                with patch("os.getcwd", return_value=str(root)):
                    api_key_loader._load_env_from_dotenv()
            self.assertEqual(os.environ["LOCAL_TEST"], "task")
            self.assertEqual(os.environ["EXPORTED_TEST"], "shell")


class Script(BaseAgent):
    def __init__(self, name, replies):
        super().__init__(name)
        self.replies = iter(replies)

    def step(self):
        text = next(self.replies)
        tokens = [{"bytes": [x]} for x in text.encode()]
        self.last_response = {
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": len(tokens) + 2,
                "completion_tokens_details": {"reasoning_tokens": 2},
            },
            "choices": [{"logprobs": {"content": tokens}}],
        }
        return text


class TestDialogue(unittest.TestCase):
    def test_no_board_or_private_prefix(self):
        a = Script(
            "Alice", ["INTERNAL: secret\nAlice: MESSAGE\n<R>Blue</R>", "Alice: MESSAGE\n<Q>When?</Q>"]
        )
        b = Script("Bob", ["Bob: MESSAGE\n<R>Then</R>", "Bob: MESSAGE\n<A>June</A>"])
        ledger = Ledger()
        turns, answer = run_conversation_protocol([a, b], ledger=ledger)
        self.assertEqual((answer, len(turns)), ("June", 4))
        self.assertEqual(
            [m.content for m in b.memory],
            ["Alice: MESSAGE\n<R>Blue</R>", "Alice: MESSAGE\n<Q>When?</Q>"],
        )
        self.assertEqual([m.content for m in a.memory], ["Bob: MESSAGE\n<R>Then</R>"])
        report = ledger.report()
        self.assertEqual(
            report["communication"], sum(len(m.content.encode()) for m in b.memory + a.memory)
        )
        self.assertEqual(report["message_count"], 3)
        self.assertEqual(len(report["calls"]), 4)

    def test_only_current_tagged_frame(self):
        text = "secret <A>bad</A>\nAlice: MESSAGE\n- <Q>who?</Q>\n- <A>yes</A>\ninternal"
        body, answer, spans = public_parts(text, "Alice", True)
        self.assertEqual(answer, "yes")
        self.assertNotIn("secret", body)
        self.assertNotIn("<A>", body)
        self.assertNotIn("internal", body)
        self.assertEqual(body, "".join(text[a:b] for a, b in spans))
        self.assertEqual(public_parts("<MESSAGE><A>yes</A></MESSAGE>", "Alice", True)[:2], ("", "yes"))

    def test_malformed_cannot_expose_internal_reasoning(self):
        for value in [
            "Private <A>leak</A>",
            "Alice: MESSAGE\n<Q>unfinished",
            "Bob: MESSAGE\n<R>wrong</R>",
            "<MESSAGE>Secret</MESSAGE>",
            "Alice: MESSAGE\n<R>ok</R>\n<R>broken",
            "Alice: MESSAGE\n<R><A>answer</A></R>",
            "Alice: MESSAGE\n<R>ok</R>\nBob: MESSAGE\n<A>bad</A>",
        ]:
            self.assertEqual(public_parts(value, "Alice", True), ("", None, []))

    def test_base_explicit_answer_does_not_leak_or_cost(self):
        a = Script("Alice", [r"Clue. \boxed{June}"])
        b = Script("Bob", [])
        ledger = Ledger()
        self.assertEqual(run_conversation([a, b], ledger=ledger)[1], "June")
        self.assertEqual(ledger.report()["communication"], len("Clue. "))
        self.assertEqual(b.memory[0].content, "Alice: Clue. ")
        self.assertEqual(public_parts("Alice: <A>a</A><A>b</A>", "Alice", False)[:2], ("", "b"))

    def test_private_frames_cannot_send_or_stop(self):
        for text in [
            "<INTERNAL><MESSAGE><R>hidden</R></MESSAGE></INTERNAL>",
            "<internal>\nAlice: MESSAGE\n<A>hidden</A>\n</internal>",
            "<INTERNAL>\nAlice: MESSAGE\n<R>hidden</R>",
            "Alice: MESSAGE\n<R><internal>hidden</internal></R>",
            "<Internal>\n<message><A>hidden</A></message>\n</Internal>",
            "<INTERNAL><INTERNAL>x</INTERNAL></INTERNAL>\nAlice: MESSAGE\n<A>hidden</A>",
            "<MESSAGE><MESSAGE><A>nested</A></MESSAGE>",
            "</internal>\nAlice: MESSAGE\n<R>clue</R>",
        ]:
            with self.subTest(text=text):
                self.assertEqual(public_parts(text, "Alice", True), ("", None, []))
                alice = Script("Alice", [text])
                bob = Script("Bob", ["Bob: MESSAGE\n<A>public</A>"])
                ledger = Ledger()
                trace, answer = run_conversation_protocol([alice, bob], ledger=ledger)
                self.assertEqual((len(trace), answer), (2, "public"))
                self.assertFalse(bob.memory)
                self.assertEqual(ledger.report()["communication"], 0)
                self.assertEqual(len(ledger.calls), 2)

    def test_private_prefix_preserves_public_offsets(self):
        header = "<INTERNAL>draft – 你好</INTERNAL>\n"
        public = "Alice: MESSAGE\n<R>accepted</R>"
        text = header + public + "\n<internal>private suffix</internal>"
        body, answer, spans = public_parts(text, "Alice", True)
        self.assertEqual((body, answer), (public, None))
        self.assertEqual(spans, [(len(header), len(header) + len(public))])
        ledger = Ledger()
        b = Script("Bob", ["Bob: MESSAGE\n<A>ok</A>"])
        run_conversation_protocol([Script("Alice", [text]), b], ledger=ledger)
        self.assertEqual(ledger.report()["communication"], len(public.encode()))
        self.assertEqual([m.content for m in b.memory], [public])

    def test_limit_is_total_speaker_turns(self):
        a = Script("Alice", ["ask"] * 5)
        b = Script("Bob", ["reply"] * 5)
        ledger = Ledger()
        transcript, answer = run_conversation([a, b], ledger=ledger)
        self.assertEqual(len(transcript), 10)
        self.assertIsNone(answer)
        self.assertEqual(ledger.report()["communication"], 40)
        self.assertEqual([c["actor"] for c in ledger.calls], ["Alice", "Bob"] * 5)

    def test_early_answer_guidance_is_not_a_hard_delay(self):
        a = Script("Alice", ["Alice: MESSAGE\n<A>June</A>"])
        b = Script("Bob", [])
        ledger = Ledger()
        _, answer = run_conversation_protocol([a, b], ledger=ledger)
        self.assertEqual((answer, ledger.report()["communication"]), ("June", 0))
        self.assertFalse(b.memory)


if __name__ == "__main__":
    unittest.main()
