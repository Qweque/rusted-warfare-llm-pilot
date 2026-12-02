import unittest

from bridge.rts.contracts import GridPoint
from bridge.rts.observations import Observation, UnitObservation
from bridge.scripted_macro import SwarmMacro, make_scripted


def unit(uid, kind, domain="land", x=50, y=50, building=False, hp=100):
    return UnitObservation(
        unit_id=uid, type=kind, domain=domain,
        point=GridPoint(x, y), hp=hp, max_hp=hp,
        building=building)


def obs(own, enemies=(), funds=0, game_s=100):
    return Observation(
        match_id="m", seq=1, game_s=game_s, map_version=1,
        own=tuple(own), enemies=tuple(enemies), funds=funds)


def base(counts):
    """Own units with the requested building/unit mix at the base."""
    own = [unit(1, "commandCenter", "build", building=True)]
    uid = 2
    for kind, n in counts.items():
        for _ in range(n):
            if kind == "builder":
                own.append(unit(uid, "c_builder"))
            elif kind == "tank":
                own.append(unit(uid, "c_tank"))
            elif kind == "artillery":
                own.append(unit(uid, "c_artillery"))
            elif kind == "hover":
                own.append(unit(uid, "hoverTank"))
            elif kind == "air":
                own.append(unit(uid, "c_helicopter", "air"))
            elif kind == "scout":
                own.append(unit(uid, "u_scout"))
            else:
                own.append(unit(uid, kind, "build", x=45 + uid % 5, y=55,
                                building=True))
            uid += 1
    return own


class SwarmMacroTests(unittest.TestCase):
    def test_first_extractor_when_none(self):
        econ, _army = SwarmMacro().act(obs(base({"c_builder": 2})))
        self.assertEqual(econ, 1)

    def test_extractors_after_turrets(self):
        own = base({"c_builder": 2, "c_turret_t1": 2, "extractorT1": 1})
        econ, _army = SwarmMacro().act(obs(own))
        self.assertEqual(econ, 1)

    def test_factories_after_extractors(self):
        own = base({"c_builder": 2, "c_turret_t1": 2, "extractorT1": 6})
        econ, _army = SwarmMacro().act(obs(own))
        self.assertEqual(econ, 2)

    def test_third_turret_before_upgrading(self):
        own = base({"c_builder": 2, "c_turret_t1": 2, "extractorT1": 6,
                    "landFactory": 5})
        econ, _army = SwarmMacro().act(obs(own, funds=100))
        self.assertEqual(econ, 3)

    def test_forward_turrets_before_the_third_extractor(self):
        own = base({"c_builder": 2, "c_turret_t1": 2, "extractorT1": 2,
                    "landFactory": 3, "tank": 10})
        econ, _army = SwarmMacro().act(obs(own, game_s=150))
        self.assertEqual(econ, 3)  # choke turret, not the unreachable pool

    def test_upgrades_wait_for_the_first_two_factories(self):
        # 1v1zd spent 2800 credits on T2 at 0:19/0:47, had no combat unit
        # until 1:15 and was overrun; production comes first, then upgrades.
        own = base({"c_builder": 2, "extractorT1": 2})
        econ, _army = SwarmMacro().act(obs(own, funds=1500, game_s=200))
        self.assertEqual(econ, 2)
        own = base({"c_builder": 2, "extractorT1": 2, "landFactory": 2})
        econ, _army = SwarmMacro().act(obs(own, funds=1500, game_s=200))
        self.assertEqual(econ, 4)

    def test_first_turret_after_the_early_economy(self):
        # Dire_Straight 2p replay: the first turret goes up at 2:33, after
        # the extractors and the factories.
        own = base({"c_builder": 2, "extractorT1": 2, "landFactory": 3})
        econ, _army = SwarmMacro().act(obs(own, funds=500, game_s=200))
        self.assertEqual(econ, 3)

    def test_third_extractor_is_an_early_goal(self):
        # Humans take the third pool in the first minutes; after 150 s it is
        # held by the AI and the attempt only kills builders.
        own = base({"c_builder": 2, "c_turret_t1": 2, "extractorT1": 2,
                    "landFactory": 3, "tank": 10})
        econ, _army = SwarmMacro().act(obs(own, game_s=60))
        self.assertEqual(econ, 1)

    def test_extractors_upgrade_once_the_early_expansion_is_over(self):
        # 10p replay: T2 at 0:36, T3 at 1:09 - upgrades matter, but the early
        # window belongs to taking the third pool first (1v1zd spent 2800 on
        # T2 and had no production when the AI arrived).
        own = base({"c_builder": 2, "c_turret_t1": 2, "extractorT1": 2,
                    "landFactory": 3, "airFactory": 1})
        econ, _army = SwarmMacro().act(obs(own, funds=1500, game_s=200))
        self.assertEqual(econ, 4)

    def test_upgrade_starts_banking_once_one_turret_is_up(self):
        # 1v1zt reached 1400 credits once at 73 s and never upgraded again;
        # asking for econ=4 from 840 lets the planner bank the reserve.
        own = base({"c_builder": 2, "c_turret_t1": 1, "extractorT1": 2,
                    "landFactory": 2})
        econ, _army = SwarmMacro().act(obs(own, funds=900, game_s=200))
        self.assertEqual(econ, 4)

    def test_no_banking_before_the_first_turret(self):
        own = base({"c_builder": 2, "extractorT1": 2, "landFactory": 2})
        econ, _army = SwarmMacro().act(obs(own, funds=900, game_s=200))
        self.assertNotEqual(econ, 4)

    def test_upgrade_waits_for_the_price(self):
        # econ=4 now means "bank toward the T2"; it is still not chosen when
        # the reserve has barely started (500 of 1400).
        own = base({"c_builder": 2, "c_turret_t1": 2, "extractorT1": 2,
                    "landFactory": 3})
        econ, _army = SwarmMacro().act(obs(own, funds=500, game_s=40))
        self.assertNotEqual(econ, 4)

    def test_forward_turrets_after_the_third_extractor(self):
        # 1v1ze: the AI took both forward pools at 106-118 s while only the
        # base AA turret existed.
        own = base({"c_builder": 2, "c_turret_t1": 1, "extractorT1": 3,
                    "landFactory": 3})
        econ, _army = SwarmMacro().act(obs(own, funds=800, game_s=120))
        self.assertEqual(econ, 3)

    def test_losing_an_extractor_does_not_switch_the_turrets_off(self):
        # 1v1zk: after the contested pool fell at ~200 s the extractor count
        # was 2, the old rule stopped asking for turrets and the base sat on
        # two turrets for the rest of the match.
        own = base({"c_builder": 2, "c_turret_t1": 2, "extractorT1": 2,
                    "landFactory": 3})
        econ, _army = SwarmMacro().act(obs(own, funds=800, game_s=200))
        self.assertEqual(econ, 3)

    def test_a_late_third_pool_does_not_shadow_upgrades(self):
        # 1v1zo: after the AI took the 55-cell pool the extractor count sat at
        # 2, econ=1 fired on 1466 of 2258 decisions and the bot ordered two
        # upgrades in the whole 604 s match.  With the army up and the third
        # pool gone, the money belongs in the extractors it still holds.
        own = base({"c_builder": 2, "c_turret_t1": 3, "extractorT1": 2,
                    "landFactory": 3, "airFactory": 1, "tank": 10})
        econ, _army = SwarmMacro().act(obs(own, funds=1900, game_s=300))
        self.assertEqual(econ, 4)

    def test_no_free_pool_stops_asking_for_extractors(self):
        # 1v1zo/1v1zp: once every pool was taken, "build another extractor"
        # still won the ladder (econ=1 on >half the decisions) and the money
        # never went to upgrades.  With the translation layer reporting zero
        # buildable pools, fall through to the upgrade rule.
        own = base({"c_builder": 2, "c_turret_t1": 3, "extractorT1": 2,
                    "landFactory": 3, "airFactory": 1, "tank": 10})
        econ, _army = SwarmMacro().act(obs(own, funds=1900, game_s=300),
                                       free_extractor_sites=0)
        self.assertEqual(econ, 4)

    def test_a_free_pool_keeps_the_rebuild_order(self):
        own = base({"c_builder": 2, "c_turret_t1": 3, "extractorT1": 1,
                    "landFactory": 3, "tank": 10})
        econ, _army = SwarmMacro().act(obs(own, funds=1900, game_s=300),
                                       free_extractor_sites=1)
        self.assertEqual(econ, 1)

    def test_a_lost_home_pool_is_still_rebuilt_late(self):
        # Dropping below two extractors means a home pool fell; that rebuild
        # stays top priority at any time of the match.
        own = base({"c_builder": 2, "c_turret_t1": 3, "extractorT1": 1,
                    "landFactory": 3, "tank": 10})
        econ, _army = SwarmMacro().act(obs(own, funds=1900, game_s=300))
        self.assertEqual(econ, 1)

    def test_air_factory_when_rich(self):
        own = base({"c_builder": 2, "c_turret_t1": 4, "extractorT1": 2,
                    "extractorT2": 1, "landFactory": 3})
        econ, _army = SwarmMacro().act(obs(own, funds=1300, game_s=300))
        self.assertEqual(econ, 7)

    def test_air_and_ground_trains_are_coordinated(self):
        own = base({"c_builder": 2, "c_turret_t1": 4, "extractorT1": 2,
                    "landFactory": 3, "airFactory": 1, "tank": 3})
        _econ, army = SwarmMacro().act(obs(own, game_s=300))
        self.assertEqual(army, 5)

    def test_scout_is_trained_first(self):
        own = base({"c_builder": 2, "c_turret_t1": 2, "extractorT1": 2,
                    "landFactory": 1, "tank": 2})
        _econ, army = SwarmMacro().act(obs(own, game_s=50))
        self.assertEqual(army, 6)

    def test_hoarded_credits_upgrade_extractors(self):
        own = base({"c_builder": 2, "c_turret_t1": 6, "extractorT1": 6,
                    "landFactory": 5, "airFactory": 1})
        econ, _army = SwarmMacro().act(obs(own, funds=3000))
        self.assertEqual(econ, 4)

    def test_defends_the_forward_extractor(self):
        own = base({"c_builder": 1, "landFactory": 1})
        own.append(unit(90, "extractorT1", "build", x=20, y=50, building=True))
        far_enemy = unit(91, "c_tank", x=25, y=50)
        _econ, army = SwarmMacro().act(obs(own, enemies=(far_enemy,)))
        self.assertEqual(army, 4)  # 30 cells from the base, 5 from the pool

    def test_ignores_enemies_far_from_every_post(self):
        own = base({"c_builder": 1, "landFactory": 1})
        own.append(unit(90, "extractorT1", "build", x=20, y=50, building=True))
        mid_enemy = unit(91, "c_tank", x=20, y=70)
        _econ, army = SwarmMacro().act(obs(own, enemies=(mid_enemy,)))
        self.assertEqual(army, 1)

    def test_no_army_without_a_factory(self):
        own = base({"c_builder": 2, "c_turret_t1": 3, "extractorT1": 6,
                    "landFactory": 0})
        _econ, army = SwarmMacro().act(obs(own))
        self.assertEqual(army, 0)

    def test_army_mixes_artillery_and_tanks(self):
        own = base({"c_builder": 2, "c_turret_t1": 3, "extractorT1": 6,
                    "landFactory": 5, "tank": 9})
        _econ, army = SwarmMacro().act(obs(own))
        self.assertEqual(army, 2)  # no artillery yet
        own = base({"c_builder": 2, "c_turret_t1": 3, "extractorT1": 6,
                    "landFactory": 5, "tank": 6, "artillery": 6})
        _econ, army = SwarmMacro().act(obs(own))
        self.assertEqual(army, 1)

    def test_hover_hulls_count_as_army(self):
        own = base({"c_builder": 2, "c_turret_t1": 3, "extractorT1": 6,
                    "landFactory": 5, "hover": 41})
        _econ, army = SwarmMacro().act(obs(own, game_s=400))
        self.assertEqual(army, 3)

    def test_no_attack_before_the_mass_threshold(self):
        own = base({"c_builder": 2, "c_turret_t1": 3, "extractorT1": 6,
                    "landFactory": 5, "tank": 39})
        _econ, army = SwarmMacro().act(obs(own, game_s=500))
        self.assertNotEqual(army, 3)

    def test_no_attack_before_the_delay(self):
        own = base({"c_builder": 2, "c_turret_t1": 3, "extractorT1": 6,
                    "landFactory": 5, "tank": 60})
        _econ, army = SwarmMacro().act(obs(own, game_s=299))
        self.assertNotEqual(army, 3)

    def test_nearby_enemy_triggers_defend(self):
        own = base({"c_builder": 2, "c_turret_t1": 3, "extractorT1": 6,
                    "landFactory": 5, "tank": 60})
        threat = [unit(99, "c_tank", x=50, y=60)]
        _econ, army = SwarmMacro().act(obs(own, threat, game_s=500))
        self.assertEqual(army, 4)

    def test_far_enemy_does_not_trigger_defend(self):
        own = base({"c_builder": 2, "c_turret_t1": 3, "extractorT1": 6,
                    "landFactory": 5, "tank": 60})
        far = [unit(99, "c_tank", x=100, y=100)]
        _econ, army = SwarmMacro().act(obs(own, far, game_s=500))
        self.assertEqual(army, 3)

    def test_make_scripted_rejects_unknown(self):
        with self.assertRaises(ValueError):
            make_scripted("nope")


if __name__ == "__main__":
    unittest.main()
