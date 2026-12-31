"""Run raw action replies through the parser and explicit inventory operations."""

from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from masbench.agent import MASAgent
from masbench.environment import MASEnvironment


class TestInteractionFields(TestCase):
    def setUp(self):
        self.actor = MASAgent.__new__(MASAgent)
        self.actor.name = "A"
        self.actor.valid_actions = ["PICK_UP", "PUT_DOWN", "STAY"]
        self.actor.history = []
        self.actor.prompt = ""
        self.actor.enable_inventory = True
        self.actor.get_inventory_display = lambda: "sand"
        self.actor.get_remaining_capacity = lambda: 3
        self.actor.get_total_carrying = lambda: 3
        self.env = MASEnvironment.__new__(MASEnvironment)
        self.env.agents = {"A": Mock(inventory_item=SimpleNamespace(item_type="sand", quantity=3))}
        self.env.explicit_interaction_enabled = True
        self.env.agent_contributions = {"A": {}}
        self.env._validate_pick_up_preconditions = Mock(
            return_value=(
                True,
                "ok",
                {"agent_pos": (1, 1), "remaining_capacity": 3, "compatible_items": {"sand": 5}},
            )
        )
        self.env._validate_put_down_preconditions = Mock(
            return_value=(True, "ok", {"agent_pos": (1, 1)})
        )
        self.env._remove_items_from_position = Mock(return_value=True)
        self.env.add_item_at_position = Mock(return_value=True)
        self.terrain = Mock(terrain_type="table", can_store_items=True)
        self.terrain.get_remaining_total.return_value = 28
        self.terrain.get_remaining_for_type.return_value = 3
        self.env.terrain_adapter = Mock()
        self.env.terrain_adapter.get_terrain_at.return_value = self.terrain

    def run_action(self, text):
        with redirect_stdout(StringIO()):
            fields = self.actor.to_action(text)
            if "move" not in fields:
                return None, False
            quantity = fields["interaction_qty"]
            if fields["move"] == "PICK_UP":
                result = self.env._execute_enhanced_pick_up("A", quantity, fields["interaction_type"])
            else:
                self.assertEqual(fields["move"], "PUT_DOWN")
                result = self.env._execute_enhanced_put_down("A", quantity, fields["interaction_type"])
        return quantity, result["success"]

    def test_positive_compact_and_explicit(self):
        for expr in ["PICK_UP 2 sand", "PICK_UP\nQTY: 2\nTYPE: sand", "PUT_DOWN 2", "PUT_DOWN\nQTY: 2"]:
            with self.subTest(expr=expr):
                self.assertEqual(self.run_action("ACTION: " + expr), (2, True))
        self.assertEqual(self.env.agent_contributions["A"], {"sand": 4})

    def test_invalid_quantity_cannot_change_inventory(self):
        for action in ("PICK_UP", "PUT_DOWN"):
            for suffix in [
                "",
                " -2 sand",
                " 0",
                " +2",
                " 2.5",
                " 2e1",
                " 2_1",
                " at (2,3)",
                " 2 (3,4)",
                "\nQTY: -2",
                "\nQTY: 2.5",
                "\nQTY: (2,3)",
                "\nQTY: 2\nQTY: 3",
                " 2\nQTY: -1",
                " 2\nQTY: 3",
                " 2 sand\nTYPE: wood",
                " 2\nACTION: STAY",
            ]:
                with self.subTest(action=action, suffix=suffix):
                    self.assertEqual(self.run_action("ACTION: " + action + suffix), (None, False))
            self.assertEqual(self.run_action("ACTION: " + action + " 4"), (4, False))
        self.env._remove_items_from_position.assert_not_called()
        self.env.add_item_at_position.assert_not_called()
        self.env.agents["A"].remove_from_inventory.assert_not_called()
        self.env.agents["A"].add_to_inventory.assert_not_called()
        self.assertEqual(self.env.agent_contributions["A"], {})

    def test_quantity_is_bounded_by_total_and_type_capacity(self):
        self.terrain.get_remaining_total.return_value = 1
        self.assertEqual(self.run_action("ACTION: PUT_DOWN 2"), (2, False))
        self.env.agents["A"].remove_from_inventory.assert_not_called()
        self.env.add_item_at_position.assert_not_called()

    def test_no_resource_substitution(self):
        for action in ("PICK_UP", "PUT_DOWN"):
            for expr in (" 2 wood", "\nQTY: 1\nTYPE: wood"):
                self.assertFalse(self.run_action("ACTION: " + action + expr)[1])
        self.env._remove_items_from_position.assert_not_called()
        self.env.agents["A"].remove_from_inventory.assert_not_called()
        self.assertEqual(self.run_action("ACTION: PICK_UP 1"), (1, True))
        available = self.env._validate_pick_up_preconditions.return_value[2]["compatible_items"]
        available["wood"] = 1
        self.assertEqual(self.run_action("ACTION: PICK_UP 1"), (1, False))
        self.assertEqual(self.run_action("ACTION: PICK_UP 1 sand"), (1, True))

    def test_one_explicit_move(self):
        self.actor.valid_actions += ["UP", "RIGHT"]
        for answer in ("ACTION: BACKUP", "ACTION: UPRIGHT", "INACTION: RIGHT",
                       "ACTION: UP\nACTION: RIGHT", "ACTION: RIGHT or UP", "MSG: ACTION: RIGHT"):
            self.assertNotIn("move", self.actor.to_action(answer))
        self.assertEqual(self.actor.to_action("Action: right")["move"], "RIGHT")

    def test_warehouse_requires_space_for_the_carried_type(self):
        self.terrain.get_remaining_for_type.return_value = 0
        self.assertEqual(self.run_action("ACTION: PUT_DOWN 3"), (3, False))
        self.env.agents["A"].remove_from_inventory.assert_not_called()
        self.env.add_item_at_position.assert_not_called()
