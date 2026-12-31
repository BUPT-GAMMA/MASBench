"""Exercise the registered Game path with controlled output and token boundaries."""

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from framework.evaluation import Ledger, aggregate
from framework.evaluation.results import transport_totals
from masbench.environment import MASEnvironment
from masbench.mechanisms import MemoryContext, MessageCandidate, RoundContext, build_bundle
from test_game_metrics import row
from test_routing import observation, preset


class FixedReply:
    """The fixture supplies one API token per UTF-8 byte for exact assertions."""

    def __init__(self, response):
        self.response = response
        self.ledger = Ledger()
        self.usage_turn = 4
        self.usage_stage = "message"
        self.last_message_call = None

    async def generate(self, prompt, **kwargs):
        if prompt.endswith("SEND: yes|no"):
            return "SEND: yes"
        if prompt.endswith("TO: <one of the candidates>"):
            return "TO: Bob"
        pieces = [bytes([b]) for b in self.response.encode("utf-8")]
        self.last_message_call = self.ledger.record(
            "message", actor="Alice", model="mock", turn=self.usage_turn, text=self.response,
            usage={"prompt_tokens": 1, "completion_tokens": len(pieces),
                   "completion_tokens_details": {"reasoning_tokens": 0}},
            pieces=pieces,
        )
        return self.response


class MessageDelivery(unittest.IsolatedAsyncioTestCase):
    async def compose(self, random, protocol, response):
        brain = FixedReply(response)
        actor = SimpleNamespace(name="Alice", brain=brain)
        hooks = build_bundle(actor, preset(random, protocol), {"seed": 42})
        actor.mechanisms = hooks
        ctx = RoundContext(3, actor.name, observation(), phase="message")
        memory = MemoryContext()
        route = await hooks.routing.select_targets(ctx, [MessageCandidate("Bob")], memory)
        self.assertEqual(list(route.recipients), ["Bob"])
        brain.usage_stage = "message"
        out = await hooks.protocol.compose(ctx, "Bob", memory, route.meta)
        self.assertNotRegex(out.prompt, r"(?i)\d+\s+char(?:acter)?s?\b")
        env = MASEnvironment.__new__(MASEnvironment)
        env.round = 3
        env.agents = {"Alice": actor}
        env.messages = []
        env.delayed_actions = {"Alice": {"subactions": {"message_phase": {"sent": []}}}}
        env._routing_record_target = Mock()
        env._record_declared_goal = Mock()
        env._queue_outgoing_message("Alice", "Bob", out.message, 0, {}, out.prompt, out.meta)
        return out, env.messages, hooks.memory, brain.ledger.report()

    async def test_unabridged_messages_and_exact_offsets(self):
        for random in (True, False):
            for protocol in (False, True):
                bodies = ["x" * (n - 1) + "!" for n in (119, 120, 121, 180, 221, 2048)]
                bodies += ['“注意”  路口\t 🛒   END.', 'STATUS', '"keep these quotes"', 'Goal:  next!']
                for body in bodies:
                    with self.subTest(random=random, protocol=protocol, size=len(body)):
                        frame = "LANE: STATUS\r\nMSG: " if protocol else ""
                        text = frame + body
                        out, sends, memory, usage = await self.compose(random, protocol, text)
                        self.assertTrue(out.send)
                        (send,) = sends
                        self.assertEqual(send["message_parts"]["llm_generated_text"], body)
                        prefix = send["message_parts"]["deterministic_text"]
                        self.assertEqual(bool(prefix), protocol)
                        self.assertEqual(send["message"], prefix + body)
                        self.assertEqual(memory.format_action_received_message("Alice", out.message), prefix + body)
                        self.assertEqual(usage["communication"], len(body.encode("utf-8")))
                        self.assertEqual(usage["messages"][0]["spans"], [[len(frame), len(text)]])

    async def test_no_header_only_sends_or_ambiguous_messages(self):
        for protocol in (False, True):
            for output in ("", "MSG:  ", "MSG: one\nMSG: two", "LANE: STATUS", "OBS_RESOURCE: none"):
                out, sends, _, usage = await self.compose(False, protocol, output)
                self.assertFalse(out.send)
                self.assertFalse(sends)
                self.assertFalse(usage["messages"])

    def test_last_send_has_no_receipt_beyond_the_episode(self):
        sample = row(config="memory_gate")
        events = [dict(call_id=0, received_round=None, body_bytes=5, sent_bytes=5)]
        sample["metadata"].update(rounds_played=1, receipts=events, transport=transport_totals(events))
        self.assertEqual(aggregate([sample])["overall"]["received_bytes"], 0)
        events[0]["received_round"] = 2
        sample["metadata"]["transport"] = transport_totals(events)
        with self.assertRaisesRegex(ValueError, "outside the episode"):
            aggregate([sample])

    def test_bytes_independent_of_fallback_and_checked_on_read(self):
        sample = row(tok=None, config="memory_gate_protocol")
        events = [dict(call_id=0, received_round=None, body_bytes=5, sent_bytes=31)]
        sample["metadata"].update(receipts=events, transport=transport_totals(events))
        other = deepcopy(sample)
        other["run_id"] = "1"
        other["metadata"]["receipts"][0]["received_round"] = 2
        other["metadata"]["transport"]["received_bytes"] = 31
        means = aggregate([sample, other])["overall"]
        self.assertEqual((means["tok"], means["tok_fixed"]), (2, 2))
        self.assertEqual(means["fallback_messages"], 2)
        self.assertEqual(means["sent_bytes"], 31)
        self.assertEqual(means["received_bytes"], 15.5)
        for key in ("body_bytes", "sent_bytes", "received_bytes"):
            wrong = deepcopy(other)
            wrong["metadata"]["transport"][key] += 1
            with self.assertRaisesRegex(ValueError, "transport totals"):
                aggregate([wrong])
        other["metadata"]["receipts"][0]["received_round"] = 3
        with self.assertRaisesRegex(ValueError, "receipt round"):
            aggregate([other])


if __name__ == "__main__":
    unittest.main()
