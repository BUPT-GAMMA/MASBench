"""Offline interface checks for Game. No remote model, key or SDK session required."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from framework import llm
from masbench.agent import view2str
from masbench.measurement import delivery_summary, map_info, normalize_score, write_result
from masbench.mechanisms import MemoryContext, RoundContext, build_bundle
from framework.evaluation import Ledger
from framework.evaluation.results import summarize_files
from test_routing import observation, preset


class TestGameAdapter(unittest.IsolatedAsyncioTestCase):
    def test_contributions_include_inactive_agents(self):
        agents = {f"Agent_{i}": {} for i in range(4)}
        self.assertIsNone(delivery_summary(agents, 4)["contribution_entropy"])
        agents["Agent_0"] = {"wood": 3, "sand": 1}
        self.assertEqual(delivery_summary(agents, 4)["contribution_entropy"], 0)
        agents["Agent_1"] = {"stone": 4}
        self.assertAlmostEqual(delivery_summary(agents, 4)["contribution_entropy"], 0.5)
        agents["Agent_2"] = agents["Agent_3"] = {"wood": 4}
        self.assertAlmostEqual(delivery_summary(agents, 4)["contribution_entropy"], 1)
        with self.assertRaises(ValueError):
            delivery_summary(agents, 5)
        with self.assertRaises(ValueError):
            delivery_summary({**agents, "Agent_0": {"wood": -1}}, 4)

    def test_explicit_pickup_requires_a_quantity_and_enforces_capacity(self):
        from masbench.environment import MASEnvironment

        env = MASEnvironment.__new__(MASEnvironment)
        env.agents = {"A": Mock()}
        env.explicit_interaction_enabled = True
        env._validate_pick_up_preconditions = Mock(
            return_value=(
                True,
                "ok",
                {"agent_pos": (1, 1), "remaining_capacity": 3, "compatible_items": {"sand": 5}},
            )
        )
        env._remove_items_from_position = Mock()
        for qty in (None, 0, 4):
            self.assertFalse(env._execute_enhanced_pick_up("A", requested_qty=qty)["success"])
        env._remove_items_from_position.assert_not_called()

    def test_score_capped_before_averaging(self):
        self.assertEqual(normalize_score(90, 60), 100)
        self.assertEqual(normalize_score(15, 60), 25)
        self.assertIsNone(normalize_score(0, 0))
        with self.assertRaises(ValueError):
            normalize_score(-1, 60)

    def test_short_unscored_trace_rejected(self):
        doc = json.loads((Path(__file__).resolve().parents[1] / "custom_map/15x15_v1.json").read_bytes())
        meta = map_info(doc, rounds=1)
        self.assertEqual(meta["reference_score"], 0)
        with TemporaryDirectory() as d:
            path = write_result(d, "sample", meta, 0, Ledger().report(), [], 1)
            self.assertTrue(path.name.startswith("unscored_"))
            with self.assertRaisesRegex(ValueError, "Unscored"):
                summarize_files([d])

    def test_window_marker_and_coordinates(self):
        for size in [4, 5]:
            for y, x in [(0, 0), (0, 14), (14, 0), (14, 14), (4, 7)]:
                grid = np.full((size, size), ".")
                lines = view2str(grid, (y, x), {"map_height": 15, "map_width": 15}).splitlines()
                columns = [int(i) for i in lines[-1].split()]
                rows = [line.split() for line in lines[:-1]]
                self.assertEqual(
                    [(int(row[0]), columns[row.index("Y") - 1]) for row in rows if "Y" in row], [(y, x)]
                )
                self.assertTrue(all(-1 <= i <= 15 for i in columns + [int(row[0]) for row in rows]))

    async def test_native_gemini_candidate_usage(self):
        response = SimpleNamespace(
            text="Wood",
            usage_metadata=SimpleNamespace(
                prompt_token_count=14,
                candidates_token_count=1,
                thoughts_token_count=2,
                total_token_count=17,
            ),
        )
        sdk = Mock()
        sdk.Client.return_value.models.generate_content.return_value = response
        with patch.object(llm, "HAS_GOOGLE_GENAI", True), patch.object(llm, "genai_new", sdk):
            brain = llm.GeminiChat("fixture")
            brain.usage_stage = "message"
            brain.actor = "Alice"
            body = await brain.generate("Describe what you see")
            brain.ledger.deliver(brain.last_message_call, ["Bob"], payload=body)
            report = brain.ledger.report()
        self.assertEqual(
            sdk.Client.return_value.models.generate_content.call_args.kwargs["config"],
            dict(temperature=0.0, top_p=1.0, max_output_tokens=4096),
        )
        self.assertEqual(report["communication"], 1)
        self.assertEqual(report["end_to_end"]["output"], 3)
        self.assertEqual(report["end_to_end"]["total"], 17)

    async def test_empty_and_invalid_messages_stay_unsent(self):
        for is_protocol, draft in [
            (False, ""),
            (True, "LANE: TABLE\nMSG:  "),
            (True, "LANE: STATUS\nMSG: draft\nMSG: duplicate"),
        ]:
            model = llm.Chat("http://unused.invalid", "fixture", model="test")

            async def generate(*args, **kwargs):
                return draft

            model.generate = generate
            model.usage_stage = "message"
            model.actor = "Alice"
            owner = SimpleNamespace(name="Alice", brain=model)
            owner.mechanisms = build_bundle(owner, preset(True, is_protocol), {"seed": 42})
            obs = observation()
            ctx = RoundContext(obs["round"], owner.name, obs, phase="message")
            result = await owner.mechanisms.protocol.compose(ctx, "Bob", MemoryContext(), {})
            self.assertFalse(result.send, (draft, result.message))
            self.assertFalse(model.ledger.report()["messages"])


if __name__ == "__main__":
    unittest.main()
