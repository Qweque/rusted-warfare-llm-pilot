"""Tests for the scripted opponents used in training and evaluation."""

import unittest

from rl.baselines import BuiltinAIReference, SwarmAI
from rl.sim import RtsEnv


class SwarmAITests(unittest.TestCase):
    """The swarm stand-in must expand first and only push with a big army."""

    def setUp(self):
        self.env = RtsEnv(seed=7)
        self.ai = SwarmAI()

    def _add_tanks(self, count):
        bx, by = self.env.base[1]
        for index in range(count):
            self.env._spawn_unit(1, "tank", bx - 40.0 + index, by - 60.0)

    def test_seeds_the_measured_worker_count(self):
        self.ai.setup(self.env, 1)
        builders = [u for u in self.env.units
                    if u.alive and u.owner == 1 and u.kind == "builder"]
        self.assertEqual(len(builders), 2 + SwarmAI.extra_builders)

    def test_the_small_reference_seeds_no_extra_workers(self):
        BuiltinAIReference().setup(self.env, 1)
        builders = [u for u in self.env.units
                    if u.alive and u.owner == 1 and u.kind == "builder"]
        self.assertEqual(len(builders), 2)

    def test_builds_defences_before_expanding(self):
        econ, army = self.ai.act(self.env, 1)

        self.assertEqual(econ, 3)  # two turrets before anything else
        self.assertIn(army, (1, 2))  # the factory keeps producing combat units

    def test_expands_extractors_once_the_defences_exist(self):
        bx, by = self.env.base[1]
        for index in range(2):
            self.env._add_building(1, "turret", bx + 60.0 + index * 40.0,
                                   by, -1)

        econ, army = self.ai.act(self.env, 1)

        self.assertEqual(econ, 1)  # one starting extractor, six wanted

    def test_defends_when_enemy_units_reach_the_base(self):
        bx, by = self.env.base[1]
        self._add_tanks(45)  # a big army, but the base is under threat
        self.env._spawn_unit(0, "tank", bx + 120.0, by + 120.0)
        self.env.time = 400.0

        econ, army = self.ai.act(self.env, 1)

        self.assertEqual(army, 4)

    def test_does_not_push_with_a_small_army(self):
        self.env.time = 400.0
        self._add_tanks(10)

        econ, army = self.ai.act(self.env, 1)

        self.assertNotEqual(army, 3)

    def test_pushes_once_the_army_is_large(self):
        self.env.time = 400.0
        self._add_tanks(40)

        econ, army = self.ai.act(self.env, 1)

        self.assertEqual(army, 3)

    def test_respects_the_attack_delay(self):
        self.env.time = 30.0
        self._add_tanks(45)

        econ, army = self.ai.act(self.env, 1)

        self.assertNotEqual(army, 3)

    def test_wants_a_much_larger_army_than_the_small_reference(self):
        self.assertGreater(SwarmAI().units_wanted,
                           BuiltinAIReference().units_wanted)
        self.assertGreater(SwarmAI().extractors_wanted,
                           BuiltinAIReference().extractors_wanted)
        # The real Impossible AI keeps several factories running; the small
        # reference stops at two and therefore never reaches a real army size.
        self.assertGreater(SwarmAI().factories_wanted, 3)


if __name__ == "__main__":
    unittest.main()
