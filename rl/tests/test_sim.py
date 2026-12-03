import unittest

from rl.baselines import EcoPolicy, RushPolicy
from rl.sim import WORLD, RtsEnv
from rl.stats import UNITS


class SimTests(unittest.TestCase):
    def test_starting_base(self):
        env = RtsEnv(seed=0)
        snap = env.snapshot()
        for owner in (0, 1):
            self.assertEqual(snap["buildings"][owner]["factory"], 1)
            self.assertEqual(snap["buildings"][owner]["extractor"], 1)
            self.assertEqual(snap["units"][owner]["builder"], 2)
            self.assertEqual(snap["units"][owner]["tank"], 2)
        self.assertEqual(env.credits, [4000.0, 4000.0])

    def test_base_income_exists_without_extractors(self):
        env = RtsEnv(seed=0)
        for building in env.buildings:
            if building.kind.startswith("extractor"):
                building.alive = False
        env.credits = [1000.0, 1000.0]
        env.step(((0, 0), (0, 0)))  # one decision = DECISION_DT seconds
        self.assertAlmostEqual(env.credits[0], 1000.0 + 29.0 * 2.0)
        self.assertAlmostEqual(env.credits[1], 1000.0 + 29.0 * 2.0)

    def test_no_buildings_means_no_base_income(self):
        env = RtsEnv(seed=0)
        for building in env.buildings:
            if building.owner == 0:
                building.alive = False
        env.credits = [1000.0, 1000.0]
        env.step(((0, 0), (0, 0)))
        self.assertEqual(env.credits[0], 1000.0)

    def test_a_lost_builder_is_replaced_at_the_base(self):
        env = RtsEnv(seed=0, max_time=600)
        for unit in env.units:
            if unit.owner == 0 and unit.kind == "builder":
                unit.alive = False
        for _ in range(9):  # 18 s, just under the 20 s replacement delay
            env.step(((0, 0), (0, 0)))
            self.assertFalse([u for u in env.units
                              if u.alive and u.owner == 0 and u.kind == "builder"])
        env.step(((0, 0), (0, 0)))  # 20 s
        builders = [u for u in env.units
                    if u.alive and u.owner == 0 and u.kind == "builder"]
        self.assertEqual(len(builders), 1)

    def test_no_builder_is_replaced_without_a_building(self):
        env = RtsEnv(seed=0, max_time=600)
        for building in env.buildings:
            if building.owner == 0:
                building.alive = False
        for unit in env.units:
            if unit.owner == 0 and unit.kind == "builder":
                unit.alive = False
        for _ in range(30):  # 60 s
            env.step(((0, 0), (0, 0)))
        self.assertFalse([u for u in env.units
                          if u.alive and u.owner == 0 and u.kind == "builder"])

    def test_layouts_are_randomised(self):
        a = RtsEnv(seed=0)
        b = RtsEnv(seed=1)
        self.assertNotEqual(tuple(a.base[0]), tuple(b.base[0]))
        # Random does not mean mirrored: the 180-degree rotation of player 0's
        # base is not where player 1 starts.
        mirror = (WORLD - a.base[0][0], WORLD - a.base[0][1])
        self.assertGreater(abs(mirror[0] - a.base[1][0]) + abs(mirror[1] - a.base[1][1]),
                           1.0)

    def test_enemy_counts_are_fog_limited(self):
        env = RtsEnv(seed=0)
        obs, _ = env.observe()
        self.assertEqual(float(obs["scalars"][20]), 0.0)  # no enemy in sight

        bx, by = env.base[0]
        env._spawn_unit(1, "tank", bx + 40.0, by + 40.0)  # inside own sight
        obs, _ = env.observe()
        self.assertGreater(float(obs["scalars"][20]), 0.0)

        env.units = [u for u in env.units if not (u.owner == 1 and u.kind == "tank")]
        ex, ey = env.base[1]
        env._spawn_unit(1, "tank", ex, ey)  # back at the far enemy base
        obs, _ = env.observe()
        self.assertEqual(float(obs["scalars"][20]), 0.0)

    def test_enemy_grid_plane_is_fog_limited(self):
        env = RtsEnv(seed=0)
        obs, _ = env.observe()
        before = float(obs["grid"][1].sum())  # visible enemy mobile units
        self.assertEqual(before, 0.0)

        bx, by = env.base[0]
        env._spawn_unit(1, "tank", bx + 30.0, by + 30.0)
        obs, _ = env.observe()
        self.assertGreater(float(obs["grid"][1].sum()), 0.0)

    def test_observation_shapes(self):
        env = RtsEnv(seed=0)
        obs0, _ = env.observe()
        self.assertEqual(obs0["scalars"].shape, (24,))
        self.assertEqual(obs0["grid"].shape, (5, 8, 8))

    def test_build_costs_credits_and_reserves_builders(self):
        env = RtsEnv(seed=0)
        env.credits = [5000.0, 5000.0]
        env.step(((2, 0), (2, 0)))  # one factory per player
        self.assertEqual(len(env.tasks), 2)
        self.assertTrue(3900.0 <= env.credits[0] <= 4100.0)
        env.credits = [5000.0, 5000.0]
        env.step(((2, 0), (2, 0)))
        self.assertEqual(len(env.tasks), 4)
        env.credits = [5000.0, 5000.0]
        env.step(((2, 0), (2, 0)))
        self.assertEqual(len(env.tasks), 4)  # all builders busy

    def test_extractor_upgrade_raises_income(self):
        env = RtsEnv(seed=0, max_time=600)
        env.credits = [5000.0, 5000.0]
        target = next(b for b in env.buildings
                      if b.owner == 0 and b.kind == "extractor")
        env.step(((4, 0), (0, 0)))
        self.assertTrue(env.upgrades)
        env.step(((0, 0), (0, 0)))
        for _ in range(80):
            if not env.upgrades:
                break
            env.step(((0, 0), (0, 0)))
        self.assertFalse(env.upgrades)
        self.assertEqual(target.kind, "extractor2")
        self.assertGreater(UNITS["extractor2"].income, UNITS["extractor"].income)

    def test_all_buildings_destroyed_ends_match_even_with_units(self):
        env = RtsEnv(seed=0, max_time=600)
        env.step(((0, 0), (0, 0)))
        for building in list(env.buildings):
            if building.owner == 1:
                env._damage("building", building.uid, 1e9, 0)
        env.step(((0, 0), (0, 0)))
        # Buildings are gone but units remain: the team is still alive.
        self.assertFalse(env.done)
        self.assertTrue(any(u.alive and u.owner == 1 for u in env.units))

    def test_match_ends_only_when_all_enemy_units_are_gone(self):
        env = RtsEnv(seed=0, max_time=600)
        env.step(((0, 0), (0, 0)))
        for building in list(env.buildings):
            if building.owner == 1:
                env._damage("building", building.uid, 1e9, 0)
        for unit in list(env.units):
            if unit.owner == 1:
                env._damage("unit", unit.uid, 1e9, 0)
        env.step(((0, 0), (0, 0)))
        self.assertTrue(env.done)
        self.assertEqual(env.winner, 0)

    def test_timeout_is_a_draw(self):
        env = RtsEnv(seed=0, max_time=4.0)
        for _ in range(5):
            env.step(((0, 0), (0, 0)))
        self.assertTrue(env.done)
        self.assertIsNone(env.winner)

    def test_no_reward_for_killing_units_or_buildings(self):
        env = RtsEnv(seed=0, max_time=600)
        # Force contact: move the two sides' tanks into each other and fight.
        env.step(((3, 3), (3, 3)))
        killed_before = list(env.value_killed)
        for _ in range(20):
            _, rewards, done, _ = env.step(((0, 0), (0, 0)))
            if not done:
                self.assertEqual(rewards, (0.0, 0.0))
        self.assertGreaterEqual(sum(env.value_killed), sum(killed_before))

    def test_rich_observation_shape_matches_real_bc_contract(self):
        from rl import real_bc

        env = RtsEnv(seed=0)
        rich, _ = env.observe(rich=True)
        self.assertEqual(rich["scalars"].shape, (real_bc.SCALARS,))
        self.assertEqual(rich["grid"].shape,
                         (real_bc.GRID_PLANES, 8, 8))
        # The first 24 scalars / 5 planes are the original observation.
        base, _ = env.observe()
        self.assertTrue((rich["scalars"][:24] == base["scalars"]).all())
        self.assertTrue((rich["grid"][:5] == base["grid"]).all())

    def test_econ_7_8_9_build_new_structures(self):
        for action, kind in ((7, "airfactory"), (8, "mechfactory"),
                             (9, "repairbay")):
            with self.subTest(action=action):
                env = RtsEnv(seed=0, max_time=600)
                env.credits = [10000.0, 10000.0]
                before = env.credits[0]
                env.step(((action, 0), (0, 0)))
                task = next(t for t in env.tasks if t.owner == 0)
                self.assertEqual(task.kind, kind)
                # Price deducted; 2 s of base + extractor income (29+8 per s)
                # was added in the same step.
                self.assertAlmostEqual(before - env.credits[0] + 74.0,
                                       UNITS[kind].price, places=4)
                for _ in range(80):
                    if not any(t.owner == 0 for t in env.tasks):
                        break
                    env.step(((0, 0), (0, 0)))
                self.assertTrue(any(b.alive and b.owner == 0 and b.kind == kind
                                    for b in env.buildings))

    def test_ground_turret_cannot_hit_air_but_antiair_can(self):
        env = RtsEnv(seed=0, max_time=600)
        env.units = []
        env._add_building(0, "turret", 500.0, 500.0, -1)
        heli = env._spawn_unit(1, "helicopter", 530.0, 500.0)
        hp0 = heli.hp
        for _ in range(20):
            env._tick(0.1)
        self.assertEqual(heli.hp, hp0)  # ground turret ignores air

        env.units = []
        env._add_building(0, "antiair", 500.0, 500.0, -1)
        heli = env._spawn_unit(1, "helicopter", 530.0, 500.0)
        hp0 = heli.hp
        for _ in range(10):
            env._tick(0.1)
        self.assertLess(heli.hp, hp0)  # anti-air turret shoots it

    def test_repair_bay_heals_a_damaged_unit(self):
        env = RtsEnv(seed=0, max_time=600)
        env.units = []
        tank = env._spawn_unit(0, "tank", 500.0, 500.0)
        tank.hp = 50.0
        env._add_building(0, "repairbay", 520.0, 500.0, -1)
        hp0 = tank.hp
        for _ in range(20):  # 2 s
            env._tick(0.1)
        self.assertGreater(tank.hp, hp0)
        self.assertLessEqual(tank.hp, UNITS["tank"].hp)

    def test_repair_bay_heals_one_unit_at_a_time(self):
        env = RtsEnv(seed=0, max_time=600)
        env.units = []
        first = env._spawn_unit(0, "tank", 500.0, 500.0)
        first.hp = 50.0
        second = env._spawn_unit(0, "tank", 510.0, 500.0)
        second.hp = 60.0
        env._add_building(0, "repairbay", 505.0, 500.0, -1)
        hp1, hp2 = first.hp, second.hp
        for _ in range(10):  # 1 s
            env._tick(0.1)
        self.assertGreater(first.hp, hp1)   # most damaged is healed
        self.assertEqual(second.hp, hp2)    # the other waits its turn

    def test_separate_produce_head_trains_independently_of_stance(self):
        env = RtsEnv(seed=0, max_time=600)
        env.credits = [10000.0, 10000.0]
        before = sum(1 for u in env.units
                     if u.alive and u.owner == 0 and u.kind == "tank")
        for _ in range(15):  # 30 s > tank build time (16.7 s)
            env.step(((0, 4, 1), (0, 0)))  # defend stance AND train a tank
        self.assertEqual(env.stance[0], "defend")
        after = sum(1 for u in env.units
                    if u.alive and u.owner == 0 and u.kind == "tank")
        self.assertGreater(after, before)

    def test_units_die_and_match_ends(self):
        env = RtsEnv(seed=0, max_time=120)
        rush = RushPolicy(attack_at=1)
        eco = EcoPolicy(attack_at=1)
        steps = 0
        while not env.done and steps < 200:
            env.step((rush.act(env, 0), eco.act(env, 1)))
            steps += 1
        self.assertTrue(env.done)
        self.assertIn(env.winner, (0, 1, None))


if __name__ == "__main__":
    unittest.main()
