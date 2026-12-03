"""Unit statistics: the policy needs range, air capability and health."""

import tempfile
import unittest
from pathlib import Path

from rl import unit_stats


class LookupTests(unittest.TestCase):
    def test_known_ranges(self):
        self.assertEqual(unit_stats.attack_range("c_tank"), 130.0)
        self.assertEqual(unit_stats.attack_range("c_artillery"), 290.0)
        self.assertEqual(unit_stats.attack_range("c_turret_t1"), 165.0)
        self.assertEqual(unit_stats.attack_range("c_antiAirTurret"), 250.0)

    def test_lookup_is_case_insensitive_and_accepts_aliases(self):
        self.assertIsNotNone(unit_stats.lookup("C_Tank"))
        self.assertEqual(unit_stats.attack_range("amphibiousJet"), 170.0)
        # Unarmed economy buildings have no weapon.
        self.assertEqual(unit_stats.attack_range("extractorT2"), 0.0)

    def test_air_capability(self):
        self.assertTrue(unit_stats.can_attack_air("c_antiAirTurret"))
        self.assertTrue(unit_stats.can_attack_air("mechMissile"))
        self.assertFalse(unit_stats.can_attack_air("c_tank"))

    def test_land_capability_separates_interceptors_from_gunships(self):
        # Interceptors are air-only: a tank may walk under them safely.
        self.assertFalse(unit_stats.can_attack_land("c_interceptor"))
        self.assertFalse(unit_stats.can_attack_land("heavyInterceptor"))
        self.assertTrue(unit_stats.can_attack_land("lightGunship"))
        self.assertTrue(unit_stats.can_attack_land("c_helicopter"))
        self.assertFalse(unit_stats.can_attack_land("spyDrone"))

    def test_unknown_mobile_unit_gets_a_ground_default(self):
        self.assertEqual(unit_stats.attack_range("mysteryTank", movement="LAND"),
                         unit_stats.UNKNOWN_MOBILE_RANGE)
        self.assertEqual(unit_stats.attack_range("mysteryTank", movement="BUILD"),
                         0.0)

    def test_reach_conversion(self):
        self.assertAlmostEqual(unit_stats.reach_cells(290), 14.5)

    def test_max_range_ignores_buildings(self):
        units = [
            {"type": "c_tank", "building": False},
            {"type": "c_turret_t1", "building": True},
            {"type": "c_artillery", "building": False},
        ]
        self.assertEqual(unit_stats.max_range(units), 290.0)


class IniParseTests(unittest.TestCase):
    def test_reads_core_and_attack_sections(self):
        text = """
[core]
name: c_artillery
price: 900
maxHp: 140

[attack]
maxAttackRange: 290
canAttackFlyingUnits: false
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "artillery.ini"
            path.write_text(text, encoding="utf-8")
            name, price, hp, attack_range, can_air, can_land = \
                unit_stats._parse_ini(path)
        self.assertEqual(name, "c_artillery")
        self.assertEqual(price, 900.0)
        self.assertEqual(hp, 140.0)
        self.assertEqual(attack_range, 290.0)
        self.assertFalse(can_air)
        self.assertTrue(can_land)

    def test_non_numeric_range_is_ignored(self):
        text = """
[core]
name: outpostT1
price: 1500
maxHp: 1500
[attack]
maxAttackRange: ${core.fogOfWarSightRange * 20 - 40}
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "outpost.ini"
            path.write_text(text, encoding="utf-8")
            _, _, _, attack_range, _, _ = unit_stats._parse_ini(path)
        self.assertIsNone(attack_range)


if __name__ == "__main__":
    unittest.main()
