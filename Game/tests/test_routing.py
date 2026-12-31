"""Offline checks for the registered Game presets, using scripted model replies."""

import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from masbench.mechanisms import (
    MemoryContext,
    MessageCandidate,
    RoundContext,
    build_bundle,
    build_effective_config,
)
from summarize_results import _extract_preset_signature
from framework.evaluation import Ledger


class ScriptedModel:
    def __init__(self, send, target):
        self.send = send
        self.target = target
        self.calls = []
        self.ledger = Ledger()
        self.usage_turn = 1
        self.usage_stage = "message"
        self.actor = "Alice"

    async def generate(self, prompt, **kwargs):
        self.calls.append(prompt)
        if prompt.endswith("SEND: yes|no"):
            reply = self.send
        elif prompt.endswith("TO: <one of the candidates>"):
            reply = self.target
        else:
            reply = "MSG: Checking the area."
            if "LANE:" in prompt:
                reply = "LANE: STATUS\n" + reply
        failed = isinstance(reply, Exception)
        call_id = self.ledger.record(
            self.usage_stage,
            turn=self.usage_turn,
            actor=self.actor,
            model="scripted",
            text="" if failed else reply,
            status="error" if failed else "ok",
            usage={
                "prompt_tokens": 10,
                "completion_tokens": 3,
                "completion_tokens_details": {"reasoning_tokens": 1},
            },
        )
        if self.usage_stage == "message" and not failed:
            self.last_message_call = call_id
        if failed:
            raise reply
        return reply


def observation(names=("Bob",), *, visible=True, resource=True):
    return {
        "round": 3,
        "position": {"x": 3, "y": 3},
        "inventory": {"display": "empty"},
        "agents_in_communication_range": {
            name: {
                "position": {"x": 5 if visible else 9, "y": 3 + i},
                "in_view_range": visible,
                "carrying_resource": "stone:2" if visible else None,
            }
            for i, name in enumerate(names)
        },
        "capacity_info": {
            "_resource_details": (
                {
                    "wood": {"position": (4, 3), "items": [{"type": "wood", "quantity": 4}]},
                }
                if resource
                else {}
            )
        },
        "target_items": {"wood": 10, "sand": 10, "stone": 10},
        "recent_messages_sent": [],
        "messages": [],
    }


def preset(random, protocol):
    return "stable_fair_" + ("protocol_" if protocol else "") + ("all_random" if random else "gate_llm")


class RoutingTests(unittest.IsolatedAsyncioTestCase):
    async def route(
        self,
        obs,
        *,
        random=False,
        protocol=False,
        send="SEND: yes",
        target="TO: Bob",
        setting=None,
        seed=42,
    ):
        model = ScriptedModel(send, target)
        owner = SimpleNamespace(name="Alice", brain=model)
        owner.mechanisms = build_bundle(owner, setting or preset(random, protocol), {"seed": seed})
        ctx = RoundContext(obs["round"], owner.name, deepcopy(obs), phase="message")
        candidates = [MessageCandidate(name) for name in obs["agents_in_communication_range"]]
        memory = MemoryContext()
        decision = await owner.mechanisms.routing.select_targets(ctx, candidates, memory)
        self.assertLessEqual(len(decision.recipients), 1)
        self.assertEqual(decision.send, bool(decision.recipients))
        outgoing = None
        if decision.send:
            (recipient,) = decision.recipients
            self.assertIn(recipient, obs["agents_in_communication_range"])
            self.assertNotEqual(recipient, owner.name)
            model.usage_stage = "message"
            outgoing = await owner.mechanisms.protocol.compose(ctx, recipient, memory, decision.meta)
            self.assertTrue(outgoing.send)
            self.assertEqual(outgoing.recipient, recipient)
            self.assertEqual(outgoing.prompt, model.calls[-1])
        self.assertEqual(ctx.obs, obs)
        report = model.ledger.report()
        self.assertEqual(report["message_phase"]["input"], 10 * len(model.calls))
        self.assertEqual(report["message_phase"]["visible"], 2 * len(model.calls))
        self.assertEqual(report["end_to_end"]["total"], 13 * len(model.calls))
        self.assertEqual(report["communication"], 0)  # A draft is not a send.
        if decision.send:
            expected = ["message"] if random else ["route_send", "route_to", "message"]
            self.assertEqual([call["stage"] for call in report["calls"]], expected)
        return decision, model.calls, outgoing

    async def test_no_routing_for_base_or_memory_only(self):
        for setting in ("base", "stable_fair_memory_only"):
            decision, calls, _ = await self.route(observation(), setting=setting)
            self.assertFalse(decision.send)
            self.assertEqual(calls, [])

    async def test_empty_and_self_only(self):
        for random in (False, True):
            for names in ((), ("Alice",)):
                decision, calls, _ = await self.route(observation(names), random=random)
                self.assertEqual(decision.meta["error_reason"], "no_candidates")
                self.assertEqual(calls, [])

    async def test_random_uses_seed_and_no_routing_calls(self):
        selections = set()
        for seed in range(8):
            for names in (("Bob", "Cara"), ("Cara", "Bob")):
                decision, calls, _ = await self.route(observation(names), random=True, seed=seed)
                self.assertEqual(len(calls), 1)
                self.assertNotIn("routing_send_response", decision.meta)
                if names[0] == "Bob":
                    selected = decision.recipients
                    selections.update(selected)
                else:
                    self.assertEqual(decision.recipients, selected)
        self.assertEqual(selections, {"Bob", "Cara"})

    async def test_no_stays_no_even_with_a_fresh_resource_or_request(self):
        for protocol in (False, True):
            obs = observation()
            for messages in ([], [{"round": 2, "agent_name": "Bob", "message": "Where is wood?"}]):
                obs["messages"] = messages
                decision, calls, _ = await self.route(obs, send="SEND: no", protocol=protocol)
                self.assertEqual(decision.meta["error_reason"], "model_send_no")
                self.assertFalse(decision.send)
                self.assertEqual(len(calls), 1)
                self.assertNotIn("routing_select_prompt", decision.meta)

    async def test_yes_with_no_new_fact_still_asks_to(self):
        for protocol in (False, True):
            decision, calls, _ = await self.route(observation(resource=False), protocol=protocol)
            self.assertEqual(decision.recipients, ["Bob"])
            self.assertEqual(len(calls), 3)
            self.assertTrue(calls[0].endswith("SEND: yes|no"))
            self.assertNotIn("TO:", calls[0])
            self.assertTrue(calls[1].endswith("TO: <one of the candidates>"))
            self.assertNotIn("SEND:", calls[1])
            self.assertEqual(calls[0].split("\n\n")[0], calls[1].split("\n\n")[0])

    async def test_recent_contact_does_not_change_recipient(self):
        obs = observation(("Bob", "Cara"))
        obs["recent_messages_sent"] = [{"round": 2, "to": "Bob", "message": "Moving west."}]
        for protocol in (False, True):
            decision, calls, outgoing = await self.route(obs, protocol=protocol)
            self.assertEqual(decision.recipients, ["Bob"])
            self.assertEqual(decision.meta["routing_selected_recipient"], "Bob")
            self.assertEqual(decision.meta["routing_select_response"], "TO: Bob")
            self.assertEqual(outgoing.recipient, "Bob")
            self.assertEqual(len(calls), 3)

    async def test_bad_send_stops_before_recipient_selection(self):
        for value in ("", "yes", "SEND: maybe", "SEND: no\nSEND: yes", RuntimeError("offline")):
            decision, calls, _ = await self.route(observation(), send=value)
            self.assertFalse(decision.send)
            self.assertEqual(len(calls), 1)

    async def test_bad_recipient_never_falls_back(self):
        for value in (
            "",
            "TO:",
            "TO: Alice",
            "TO: Cara",
            "TO: Bob, Cara",
            "TO: Bob\nTO: Cara",
            "TO: B.ob",
            RuntimeError("offline"),
        ):
            decision, calls, _ = await self.route(observation(), target=value)
            self.assertFalse(decision.send)
            self.assertEqual(len(calls), 2)

    async def test_same_recipient_same_prompt_and_message(self):
        for protocol in (False, True):
            for source in ("visible", "memory"):
                obs = observation(("Bob", "Cara"), resource=False)
                obs["inventory"] = {"type": "wood", "quantity": 1, "display": "wood:1"}
                field = "tables_info" if source == "visible" else "kb_nearest_tables"
                x = 4 if source == "visible" else 9
                obs[field] = [
                    {
                        "position": {"x": x, "y": 4},
                        "remaining_capacity": 4,
                        "remaining_by_type": {"stone": 4},
                    }
                ]
                rd, rc, rm = await self.route(obs, random=True, protocol=protocol)
                gd, gc, gm = await self.route(obs, protocol=protocol, target=f"TO: {rm.recipient}")
                self.assertEqual((len(rc), len(gc)), (1, 3))
                self.assertEqual(
                    rd.meta["routing_message_contract"], gd.meta["routing_message_contract"]
                )
                self.assertEqual(rm.prompt, gm.prompt)
                self.assertEqual(rm.message, gm.message)
                self.assertIn(f"({x},4)", rm.prompt)
                self.assertIn("stone:2", rm.prompt)
                self.assertIn("wood:1", rm.prompt)
                self.assertEqual("LANE:" in rm.prompt, protocol)

    async def test_out_of_view_load_is_unknown(self):
        for protocol in (False, True):
            obs = observation(visible=False)
            # Even if a stale value is supplied, the visibility flag takes precedence.
            obs["agents_in_communication_range"]["Bob"]["carrying_resource"] = "stone:99"
            _, random_calls, rm = await self.route(obs, random=True, protocol=protocol)
            _, gate_calls, gm = await self.route(obs, protocol=protocol)
            self.assertEqual(rm.prompt, gm.prompt)
            self.assertIn("(9,3)", gm.prompt)
            self.assertIn("unknown", gm.prompt)
            for request in random_calls + gate_calls:
                self.assertNotIn("stone:99", request)

    async def test_missing_visibility_does_not_expose_cached_load(self):
        for protocol in (False, True):
            for random in (False, True):
                obs = observation(visible=False)
                target = obs["agents_in_communication_range"]["Bob"]
                target.pop("in_view_range")
                target["carrying_resource"] = "stone:99"
                decision, calls, _ = await self.route(obs, random=random, protocol=protocol)
                self.assertEqual(decision.meta["routing_selected_carrying"], "none")
                self.assertNotIn("routing_selected_carrying_qty", decision.meta)
                for request in calls:
                    self.assertNotIn("stone:99", request)

    def test_versioned_runs_are_grouped_separately(self):
        for random in (False, True):
            for protocol in (False, True):
                name = preset(random, protocol)
                config = build_effective_config(name)
                self.assertEqual(config["routing"]["implementation_version"], 2)
                old = {"mechanism_preset": name}
                new = dict(old, mechanism_effective_config=config)
                self.assertEqual(_extract_preset_signature(old, Path("."))["mode"], name)
                self.assertEqual(_extract_preset_signature(new, Path("."))["mode"], name + "@v2")


if __name__ == "__main__":
    unittest.main()
