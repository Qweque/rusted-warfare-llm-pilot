import unittest

from bridge.llm_directive import Directive, goal_step, parse_directive


def counts(**overrides):
    base = {"extractor": 0, "factory": 0, "turret": 0, "airfactory": 0,
            "tank": 0, "artillery": 0, "air": 0}
    base.update(overrides)
    return base


class ParseDirectiveTests(unittest.TestCase):
    def test_minimal_valid_directive(self):
        d = parse_directive({
            "econ_priority": ["extractor", "factory"],
            "targets": {"extractor": 2, "factory": 3},
            "tank_share": 0.6, "artillery_share": 0.4,
            "posture": "defend",
            "valid_until_game_s": 120,
        }, now_s=100)
        self.assertEqual(d.econ_priority, ("extractor", "factory"))
        self.assertEqual(d.targets["extractor"], 2)
        self.assertEqual(d.targets["factory"], 3)
        self.assertAlmostEqual(d.tank_share, 0.6)
        self.assertEqual(d.posture, "defend")

    def test_unknown_entries_are_dropped_and_duplicates_removed(self):
        d = parse_directive({"econ_priority": ["extractor", "extractor",
                                               "nope", "turret"]})
        self.assertEqual(d.econ_priority, ("extractor", "turret"))

    def test_no_known_priority_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_directive({"econ_priority": ["attack_their_base"]})

    def test_zero_army_shares_are_rejected(self):
        with self.assertRaises(ValueError):
            parse_directive({"econ_priority": ["extractor"],
                             "tank_share": 0, "artillery_share": 0})

    def test_unknown_posture_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_directive({"econ_priority": ["extractor"],
                             "posture": "rush"})

    def test_shares_are_normalised(self):
        d = parse_directive({"econ_priority": ["extractor"],
                             "tank_share": 3, "artillery_share": 1})
        self.assertAlmostEqual(d.tank_share, 0.75)
        self.assertAlmostEqual(d.artillery_share, 0.25)

    def test_missing_validity_gets_the_default_ttl(self):
        d = parse_directive({"econ_priority": ["extractor"]}, now_s=50,
                            default_ttl_s=20)
        self.assertEqual(d.valid_until_game_s, 70)

    def test_past_validity_is_pushed_to_the_ttl(self):
        d = parse_directive({"econ_priority": ["extractor"],
                             "valid_until_game_s": 10}, now_s=50,
                            default_ttl_s=15)
        self.assertEqual(d.valid_until_game_s, 65)


class GoalStepTests(unittest.TestCase):
    def directive(self, **overrides):
        payload = {
            "econ_priority": ["extractor", "factory", "turret"],
            "targets": {"extractor": 3, "factory": 3, "turret": 2},
            "tank_share": 0.5, "artillery_share": 0.5,
            "posture": "produce",
            "valid_until_game_s": 1000,
        }
        payload.update(overrides)
        return parse_directive(payload, now_s=0)

    def test_priority_is_executed_literally(self):
        d = self.directive()
        econ, _army = goal_step(d, counts(extractor=0), game_s=100)
        self.assertEqual(econ, 1)
        econ, _army = goal_step(d, counts(extractor=3, factory=0), game_s=100)
        self.assertEqual(econ, 2)
        econ, _army = goal_step(d, counts(extractor=3, factory=3, turret=0),
                                game_s=100)
        self.assertEqual(econ, 3)
        econ, _army = goal_step(d, counts(extractor=3, factory=3, turret=2),
                                game_s=100)
        self.assertEqual(econ, 0)

    def test_extractor_target_is_capped_to_buildable_pools(self):
        # skirmish-llm1: the model asked for a fourth pool on a map with three
        # buildable ones; econ stayed 1 for all 1462 decisions.
        d = self.directive(targets={"extractor": 4, "factory": 3,
                                    "turret": 2})
        econ, _army = goal_step(d, counts(extractor=3), game_s=100,
                                extractor_cap=3)
        self.assertEqual(econ, 2)  # extractor satisfied -> factory next

    def test_unlimited_pool_target_is_unchanged_without_a_cap(self):
        d = self.directive(targets={"extractor": 4, "factory": 3,
                                    "turret": 2})
        econ, _army = goal_step(d, counts(extractor=3), game_s=100)
        self.assertEqual(econ, 1)

    def test_upgrade_target_maps_to_the_upgrade_action(self):
        d = self.directive(econ_priority=["upgrade_extractor"],
                           upgrade_extractor=True)
        econ, _army = goal_step(d, counts(extractor=3), game_s=100)
        self.assertEqual(econ, 4)

    def test_upgrade_is_skipped_when_not_asked(self):
        d = self.directive(econ_priority=["upgrade_extractor"],
                           upgrade_extractor=False)
        econ, _army = goal_step(d, counts(extractor=3), game_s=100)
        self.assertEqual(econ, 0)

    def test_posture_drives_movement(self):
        self.assertEqual(goal_step(self.directive(posture="attack"),
                                   counts(), 100)[1], 3)
        self.assertEqual(goal_step(self.directive(posture="defend"),
                                   counts(), 100)[1], 4)

    def test_mix_fills_the_underrepresented_hull(self):
        d = self.directive(tank_share=0.6, artillery_share=0.4)
        # 6/10 tanks is exactly the target -> artillery next.
        self.assertEqual(goal_step(d, counts(tank=6, artillery=4), 100)[1], 2)
        # 3/10 tanks is under the target -> tank next.
        self.assertEqual(goal_step(d, counts(tank=3, artillery=7), 100)[1], 1)
        # Empty army: tank first.
        self.assertEqual(goal_step(d, counts(), 100)[1], 1)

    def test_air_threat_pulls_the_tank_branch_for_the_aa_hull(self):
        d = self.directive(aa_hulls=2)
        _econ, army = goal_step(d, counts(tank=6, artillery=4), game_s=100,
                                air_threat=True, aa_hulls=0)
        self.assertEqual(army, 1)


class DirectiveExpiryTests(unittest.TestCase):
    def test_expiry_is_by_game_second(self):
        d = Directive(valid_until_game_s=120)
        self.assertFalse(d.expired(119.9))
        self.assertTrue(d.expired(120.1))


if __name__ == "__main__":
    unittest.main()
