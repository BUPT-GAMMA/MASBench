"""Exercise map writeback, observations and actual action prompts without a model."""

import json
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, patch

from masbench import MASAgent, MASEnvironment, MASLogger

MAP = Path(__file__).resolve().parents[1] / "custom_map" / "15x15_v1.json"
COLLECT = ("DOWN", "RIGHT", "PICK_UP 4 wood")
DELIVER = ("RIGHT", "RIGHT", "RIGHT", "UP", "PUT_DOWN 4")
LEAVE = ("DOWN", "RIGHT", "RIGHT", "RIGHT")


class TestMapMemory(IsolatedAsyncioTestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(redirect_stdout(StringIO()))
        stack.enter_context(patch("masbench.environment.init"))
        stack.enter_context(patch("masbench.environment.OutputManager", return_value=None))
        # No object is pushed on this route. Skip the external push-force solver.
        stack.enter_context(patch.object(MASEnvironment, "update_B", return_value=None))
        stack.enter_context(patch.object(MASEnvironment, "render", return_value=""))
        self.log_dir = stack.enter_context(TemporaryDirectory())

    def game(self, preset="base", view_memory=0):
        agents = {}
        for index in range(4):
            name = f"Agent_{index}"
            agents[name] = MASAgent(
                name, Mock(spec=["system"]), "", mechanism_preset=preset,
                enable_inventory=True, carrying_capacity=4, history_memory=0, view_memory=view_memory,
            )
        env = MASEnvironment(
            "map-test", agents, Mock(log_dir=self.log_dir), task="Foraging",
            custom_map=json.loads(MAP.read_text(encoding="utf-8")),
            mechanism_preset=preset, messages_enabled=False, message_phase_enabled=False,
        )
        return env, agents["Agent_0"]

    async def follow(self, env, actor, steps):
        for step in steps:
            actor.gen_prompt(env.obs(actor), {})
            await env.act(actor, actor.to_action("ACTION: " + step))
            env.update()
            env.clear_round_obs_cache()
            if actor.mechanism_preset == "base":
                self.assertEqual(actor.known_map, {})
                self.assertEqual(actor.views, [])
                self.assertNotIn("KB nearest hints:", actor.prompt)

    async def test_base_collect_deliver_and_leave(self):
        env, actor = self.game()
        with patch.object(actor, "_kb_merge_entry", wraps=actor._kb_merge_entry) as merge:
            await self.follow(env, actor, COLLECT)
            self.assertEqual(actor.get_total_carrying(), 4)
            obs = env.obs(actor)
            self.assertTrue(obs["last_action_feedback"]["success"])
            self.assertIn("Items at your current tile: wood:10", actor.gen_prompt(obs, {}))
            await self.follow(env, actor, DELIVER)
            self.assertEqual(env.agent_contributions[actor.name]["wood"], 4)
            self.assertEqual(actor.get_total_carrying(), 0)
            await self.follow(env, actor, LEAVE)
            merge.assert_not_called()
        obs = env.obs(actor)
        self.assertEqual(obs["position"], {"x": 9, "y": 11})
        self.assertEqual(obs["kb_nearest_items"], [])
        self.assertEqual(obs["kb_nearest_tables"], [])
        prompt = actor.gen_prompt(obs, {})
        self.assertIn("Current Step:", prompt)
        self.assertNotIn("(3,11)", prompt.replace(" ", ""))
        self.assertNotIn("(6,12)", prompt.replace(" ", ""))

    async def test_ground_drop_does_not_write_a_resource_hint(self):
        env, actor = self.game()
        await self.follow(env, actor, COLLECT + ("RIGHT", "PUT_DOWN 4 wood"))
        self.assertEqual(actor.get_total_carrying(), 0)
        self.assertIn("Items at your current tile: wood:4", actor.gen_prompt(env.obs(actor), {}))
        self.assertEqual(env.obs(actor)["kb_nearest_items"], [])

    def test_base_rejects_direct_map_writes(self):
        _, actor = self.game()
        for source in ("env", "msg", "view"):
            with self.subTest(source=source):
                actor._kb_merge_entry((14, 1), {"items": {"wood": 2}}, source, 1)
                self.assertEqual(actor.known_map, {})

    def test_base_disables_raw_grid_history_on_construction_and_reset(self):
        env, actor = self.game(view_memory=5)
        actor.gen_prompt(env.obs(actor), {})
        self.assertEqual(actor.views, [])
        actor.views.append("old view")
        actor.mechanisms.memory.reset()
        self.assertEqual(actor.views, [])
        prompt = actor.gen_prompt(env.obs(actor), {})
        self.assertIn("Current Step:", prompt)
        self.assertNotIn("old view", prompt)

    def test_preloaded_map_and_stale_observation_are_ignored(self):
        env, actor = self.game()
        actor.known_map = {
            (14, 1): {"terrain_type": "resource", "items": {"wood": 2}},
            (13, 1): {"terrain_type": "table", "remaining_capacity": 7},
        }
        obs = env.obs(actor)
        self.assertEqual(obs["kb_nearest_items"], [])
        self.assertEqual(obs["kb_nearest_tables"], [])
        self.assertEqual(actor._kb_format_memory_section(obs), "")
        self.assertEqual(actor._collect_candidate_tables({}), [])
        self.assertEqual(actor._collect_candidate_resources({}), [])
        self.assertEqual(actor._proto_v2_pick_goal_table({}), "unknown")
        obs["kb_nearest_items"] = [{"position": {"x": 14, "y": 1}, "items": {"wood": 2}, "distance": 3}]
        obs["kb_nearest_tables"] = [{"position": {"x": 13, "y": 1}, "remaining_capacity": 7, "distance": 4}]
        self.assertNotIn("KB nearest hints:", actor.gen_prompt(obs, {}))
        logger = MASLogger("map-test", {}, self.log_dir)
        logger.log_game_state(env, 0, 0)
        snapshot = logger.memory_logs[-1]["agents"][actor.name]
        self.assertEqual(snapshot["items"], [])
        self.assertEqual(snapshot["tables"], [])
        self.assertEqual(snapshot["mechanism_memory"]["known_map_size"], 0)
        actor.mechanisms.memory.reset()
        self.assertEqual(actor.known_map, {})

    async def test_silent_memory_still_retains_and_expires_tiles(self):
        env, actor = self.game("stable_fair_memory_only")
        await self.follow(env, actor, COLLECT + DELIVER)
        self.assertEqual(actor.known_map[(3, 11)]["items"]["wood"], 10)
        self.assertEqual(actor.known_map[(6, 12)]["remaining_capacity"], 24)
        await self.follow(env, actor, LEAVE)
        prompt = actor.gen_prompt(env.obs(actor), {})
        self.assertIn("items@(3,11): wood:10", prompt)
        self.assertIn("table@(6,12), rem=24", prompt)
        await self.follow(env, actor, ("STAY",) * 10)
        prompt = actor.gen_prompt(env.obs(actor), {})
        for xy in ((3, 11), (6, 12)):
            self.assertNotIn(xy, actor.known_map)
            self.assertNotIn(str(xy).replace(" ", ""), prompt.replace(" ", ""))
