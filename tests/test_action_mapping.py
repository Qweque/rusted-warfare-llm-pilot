"""Tests for the macro-action -> bridge-command translation."""

import json
import unittest

from bridge.action_mapping import (MAX_EXTRACTORS,
                                   _air_all_threats, _air_avoid_goal,
                                   _air_threats_for, _extractor_cap,
                                   _extractor_count,
                                   _kite_commands, free_extractor_sites,
                                   plan_actions)
from bridge.rts.contracts import GridPoint
from bridge.rts.observations import Observation, UnitObservation
from rl import unit_stats

# ---------------------------------------------------------------- footprints
FOOT_EXTRACTOR = {"w": 1, "h": 1, "ox": 0, "oy": 0}
FOOT_FACTORY = {"w": 3, "h": 5, "ox": -1, "oy": -1}
FOOT_TURRET = {"w": 3, "h": 3, "ox": -1, "oy": -1}
FOOT_CC = {"w": 3, "h": 4, "ox": -1, "oy": -1}


def detail(action_id, target_type, *, building=False, produces=False,
           footprint=None, available=True):
    item = {
        "id": action_id,
        "target_type": target_type,
        "building": building,
        "produces_unit": produces,
        "available": available,
    }
    if footprint is not None:
        item["footprint"] = dict(footprint)
    return item


BUILD_EXTRACTOR = detail(
    "b_extractorT1", "extractorT1", building=True, footprint=FOOT_EXTRACTOR)
BUILD_FACTORY = detail(
    "b_landFactory", "landFactory", building=True, footprint=FOOT_FACTORY)
BUILD_TURRET = detail(
    "b_turretT1", "turretT1", building=True, footprint=FOOT_TURRET)
BUILD_AA_TURRET = detail(
    "b_c_antiAirTurret", "c_antiAirTurret", building=True, footprint=FOOT_TURRET)

UPGRADE_EXTRACTOR_T2 = detail(
    "up_extractorT2", "extractorT2", building=True, footprint=FOOT_EXTRACTOR)
UPGRADE_EXTRACTOR_T3 = detail(
    "up_extractorT3", "extractorT3", building=True, footprint=FOOT_EXTRACTOR)
UPGRADE_FACTORY_T2 = detail(
    "up_landFactoryT2", "landFactoryT2", building=True, footprint=FOOT_FACTORY)

BUILD_AIR_FACTORY = detail(
    "b_airFactory", "airFactory", building=True, footprint=FOOT_FACTORY)
BUILD_MECH_FACTORY = detail(
    "b_mechFactory", "mechFactory", building=True, footprint=FOOT_FACTORY)
BUILD_SEA_FACTORY = detail(
    "b_seaFactory", "seaFactory", building=True, footprint=FOOT_FACTORY)
# No ini definition, so the observation may omit the footprint.
BUILD_REPAIRBAY = detail("b_repairbay", "repairbay", building=True)

TRAIN_TANK = detail("u_c_tank", "c_tank", produces=True)
TRAIN_HELICOPTER = detail("u_c_helicopter", "c_helicopter", produces=True)
TRAIN_ARTILLERY = detail("u_c_artillery", "c_artillery", produces=True)
TRAIN_BUILDER = detail("u_builder", "builder", produces=True)
# Anti-air capable hull the factory offers (hover tank); the plain c_tank
# cannot shoot at flying units at all.
TRAIN_AA = detail("u_aa", "hoverTank", produces=True)


# -------------------------------------------------------------------- helpers
def make_unit(unit_id, kind, x, y, *, domain="land", building=False,
              progress=1.0, footprint=None, queue=(), details=(), action="idle"):
    if isinstance(footprint, dict):
        footprint = (footprint["w"], footprint["h"],
                     footprint["ox"], footprint["oy"])
    return UnitObservation(
        unit_id=unit_id,
        type=kind,
        domain=domain,
        point=GridPoint(x, y),
        hp=100,
        max_hp=100,
        building=building,
        progress=progress,
        action=action,
        footprint=footprint,
        production_queue=tuple(queue),
        action_details=tuple(details),
    )


def command_center(unit_id=1, x=10, y=10):
    return make_unit(unit_id, "commandCenter", x, y, domain="build",
                     building=True, footprint=FOOT_CC)


def builder(unit_id=2, x=11, y=11, details=(BUILD_EXTRACTOR,), action="idle"):
    return make_unit(unit_id, "builder", x, y, domain="build", details=details,
                     action=action)


def factory(unit_id, x, y, *, details=(TRAIN_TANK,), queue=(), progress=1.0):
    return make_unit(unit_id, "landFactory", x, y, domain="build",
                     building=True, footprint=FOOT_FACTORY,
                     progress=progress, queue=queue, details=details)


def make_map(rows, resources=()):
    return {
        "width": len(rows[0]),
        "height": len(rows),
        "rows": list(rows),
        "resources": [{"x": x, "y": y} for x, y in resources],
    }


def land_map(size=24, resources=()):
    return make_map(["." * size for _ in range(size)], resources)


def make_obs(own=(), enemies=(), *, match="match-1", seq=1, game_s=10,
             funds=1000):
    return Observation(
        match_id=match,
        seq=seq,
        game_s=game_s,
        map_version=1,
        own=tuple(own),
        enemies=tuple(enemies),
        funds=funds,
    )


def cells_of(x, y, footprint):
    return {
        (x + dx, y + dy)
        for dx in range(footprint["w"])
        for dy in range(footprint["h"])
    }


# ---------------------------------------------------------------------- tests
class ExtractorSiteTests(unittest.TestCase):
    def test_uses_nearest_free_resource_and_resource_coordinates(self):
        blocker = factory(9, 13, 10)  # footprint origin (12, 9) covers (12, 10)
        obs = make_obs(own=(command_center(), builder(), blocker))
        map_data = land_map(24, resources=[(12, 10), (16, 10)])

        plan = plan_actions(obs, map_data, econ=1, army=0)

        self.assertEqual(len(plan), 1)
        command = plan[0]
        self.assertEqual(command["kind"], "build")
        self.assertEqual(command["building"], "extractorT1")
        self.assertEqual(command["action"], "b_extractorT1")
        self.assertEqual(command["builder_ids"], [2])
        self.assertEqual((command["x"], command["y"]), (16, 10))
        self.assertEqual(command["footprint"], FOOT_EXTRACTOR)

    def test_enemy_footprint_also_blocks_a_resource(self):
        enemy_factory = factory(90, 13, 10)
        obs = make_obs(own=(command_center(), builder()), enemies=(enemy_factory,))
        # (12, 10) is covered by the enemy footprint; (36, 10) is outside both
        # the footprint and the "don't build under enemy guns" clearance.
        map_data = land_map(40, resources=[(12, 10), (36, 10)])

        plan = plan_actions(obs, map_data, econ=1, army=0)

        self.assertEqual(len(plan), 1)
        self.assertEqual((plan[0]["x"], plan[0]["y"]), (36, 10))

    def test_all_resources_occupied_returns_empty(self):
        blocker = factory(9, 13, 10)  # covers (12, 10) and (13, 10)
        obs = make_obs(own=(command_center(), builder(), blocker))
        map_data = land_map(24, resources=[(12, 10), (13, 10)])

        self.assertEqual(plan_actions(obs, map_data, econ=1, army=0), [])

    def test_no_command_center_means_no_build(self):
        obs = make_obs(own=(builder(),))
        map_data = land_map(24, resources=[(12, 10)])

        self.assertEqual(plan_actions(obs, map_data, econ=1, army=0), [])

    def test_a_pending_site_is_not_chosen_again(self):
        # A site that has been ordered but has not appeared yet must count as
        # taken, otherwise the next decision (12 s later) re-clicks the same
        # pool and both builders walk to one extractor.
        obs = make_obs(own=(command_center(), builder()))
        map_data = land_map(24, resources=[(12, 10), (16, 10)])

        plan = plan_actions(obs, map_data, econ=1, army=0,
                            pending_cells={(12, 10)})

        self.assertEqual(len(plan), 1)
        self.assertEqual((plan[0]["x"], plan[0]["y"]), (16, 10))


class BusyBuilderTests(unittest.TestCase):
    """A builder walking to a site must not be sent to another one."""

    def test_a_busy_builder_gets_no_second_site(self):
        # While walking to the first site the order reads "move"; the runner
        # passes that builder's id so the planner does not treat it as idle.
        # Observed live: builder 255 was sent to three extractor sites within
        # two seconds at match start.
        obs = make_obs(own=(command_center(), builder(action="move")))
        map_data = land_map(24, resources=[(16, 10)])

        plan = plan_actions(obs, map_data, econ=1, army=0,
                            busy_builder_ids={2})

        self.assertEqual(plan, [])

    def test_the_second_builder_still_takes_the_next_site(self):
        obs = make_obs(own=(command_center(),
                            builder(2, 11, 11, action="move"),
                            builder(3, 12, 12)))
        map_data = land_map(24, resources=[(16, 10)])

        plan = plan_actions(obs, map_data, econ=1, army=0,
                            busy_builder_ids={2})

        self.assertEqual([command["kind"] for command in plan], ["build"])
        self.assertEqual(plan[0]["builder_ids"], [3])


class ExtractorSafetyTests(unittest.TestCase):
    """An unescorted builder should not walk across the map for a pool."""

    def test_a_pool_beyond_the_early_reach_is_not_used(self):
        obs = make_obs(own=(command_center(), builder()))
        map_data = land_map(110, resources=[(80, 10)])  # 70 cells away

        self.assertEqual(plan_actions(obs, map_data, econ=1, army=0), [])

    def test_an_enemy_near_the_base_disables_early_expansion(self):
        enemy = make_unit(90, "c_tank", 20, 10)  # 10 cells from the base
        obs = make_obs(own=(command_center(), builder()), enemies=(enemy,))
        map_data = land_map(110, resources=[(61, 10)])  # 51 cells away

        self.assertEqual(plan_actions(obs, map_data, econ=1, army=0), [])

    def test_early_quiet_takes_the_centre_pool_without_turret_cover(self):
        obs = make_obs(own=(command_center(), builder()), game_s=100)
        map_data = land_map(110, resources=[(61, 10)])  # 51 cells away

        plan = plan_actions(obs, map_data, econ=1, army=0)

        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0]["building"], "extractorT1")
        self.assertEqual((plan[0]["x"], plan[0]["y"]), (61, 10))

    def test_the_nearest_pool_inside_range_is_still_used(self):
        obs = make_obs(own=(command_center(), builder()))
        map_data = land_map(110, resources=[(12, 10), (70, 10)])

        plan = plan_actions(obs, map_data, econ=1, army=0)

        self.assertEqual(len(plan), 1)
        self.assertEqual((plan[0]["x"], plan[0]["y"]), (12, 10))

    def test_a_pool_next_to_a_visible_enemy_is_skipped(self):
        enemy = make_unit(5, "c_tank", 34, 10)
        obs = make_obs(own=(command_center(), builder()), enemies=(enemy,))
        # (30, 10) is 4 cells from the enemy; (12, 10) is 22 cells away.
        map_data = land_map(40, resources=[(30, 10), (12, 10)])

        plan = plan_actions(obs, map_data, econ=1, army=0)

        self.assertEqual(len(plan), 1)
        self.assertEqual((plan[0]["x"], plan[0]["y"]), (12, 10))

    def test_a_distant_enemy_does_not_block_the_pool(self):
        enemy = make_unit(5, "c_tank", 36, 30)
        obs = make_obs(own=(command_center(), builder()), enemies=(enemy,))
        map_data = land_map(40, resources=[(22, 10)])

        plan = plan_actions(obs, map_data, econ=1, army=0)

        self.assertEqual(len(plan), 1)
        self.assertEqual((plan[0]["x"], plan[0]["y"]), (22, 10))


class FallbackBuildTests(unittest.TestCase):
    """When the requested structure has no valid site, build another one.

    On Dire_Straight only two pools are within the safe extractor radius, so
    "build extractor" becomes impossible after the early game; idling the
    builder there froze the whole economy in the real match.
    """

    def setUp(self):
        self.builder = builder(details=(BUILD_EXTRACTOR, BUILD_FACTORY,
                                        BUILD_TURRET))

    def test_no_extractor_site_falls_back_to_a_factory(self):
        obs = make_obs(own=(command_center(), self.builder))
        map_data = land_map(110, resources=[(80, 10)])  # 70 cells away

        plan = plan_actions(obs, map_data, econ=1, army=0)

        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0]["kind"], "build")
        self.assertEqual(plan[0]["building"], "landFactory")

    def test_the_factory_cap_ends_substitution(self):
        # No turret substitution either: the surplus should become units.
        own = [command_center(), self.builder]
        own += [factory(10 + i, 2, 2 + i) for i in range(3)]
        obs = make_obs(own=tuple(own))

        plan = plan_actions(obs, land_map(40), econ=1, army=0)

        self.assertEqual([c for c in plan if c["kind"] == "build"], [])

    def test_late_game_substitution_becomes_a_turret(self):
        # 1v1zf: after the pools were gone the builder idled at 240-300 s
        # while the AI's ground army grew; a turret at the choke is the
        # cheapest way to hold it.
        own = [command_center(), self.builder]
        own += [factory(10 + i, 2, 2 + i) for i in range(3)]
        obs = make_obs(own=tuple(own), game_s=250)
        map_data = land_map(110, resources=[(80, 80)])  # 99 cells away

        plan = plan_actions(obs, map_data, econ=1, army=0)

        builds = [c for c in plan if c["kind"] == "build"]
        self.assertEqual(len(builds), 1, plan)
        self.assertEqual(builds[0]["building"], "turretT1")

    def test_no_op_econ_does_not_fall_back(self):
        obs = make_obs(own=(command_center(), self.builder))
        map_data = land_map(110, resources=[(80, 10)])

        self.assertEqual(plan_actions(obs, map_data, econ=0, army=0), [])


class BlockedCellTests(unittest.TestCase):
    """Cells the engine refused earlier are skipped by later plans."""

    def test_a_blocked_resource_is_not_used_again(self):
        obs = make_obs(own=(command_center(), builder()))
        map_data = land_map(24, resources=[(12, 10), (18, 10)])

        plan = plan_actions(obs, map_data, econ=1, army=0,
                            blocked_cells={(12, 10)})

        self.assertEqual(len(plan), 1)
        self.assertEqual((plan[0]["x"], plan[0]["y"]), (18, 10))

    def test_blocked_footprint_forces_a_different_site(self):
        obs = make_obs(own=(command_center(),
                            builder(details=(BUILD_EXTRACTOR, BUILD_FACTORY))))
        map_data = land_map(30)

        baseline = plan_actions(obs, map_data, econ=2, army=0)[0]
        refused = cells_of(baseline["x"], baseline["y"], FOOT_FACTORY)
        plan = plan_actions(obs, map_data, econ=2, army=0,
                            blocked_cells=refused)

        self.assertEqual(len(plan), 1)
        placed = cells_of(plan[0]["x"], plan[0]["y"], FOOT_FACTORY)
        self.assertFalse(placed & refused)
        self.assertTrue(all(map_data["rows"][cy][cx] == "."
                            for cx, cy in placed))

    def test_blocked_cells_do_not_disturb_other_buildings(self):
        obs = make_obs(own=(command_center(), builder()))
        map_data = land_map(24, resources=[(12, 10)])

        plan = plan_actions(obs, map_data, econ=1, army=0,
                            blocked_cells={(20, 20)})

        self.assertEqual(len(plan), 1)
        self.assertEqual((plan[0]["x"], plan[0]["y"]), (12, 10))


class BuildSiteTests(unittest.TestCase):
    def test_factory_build_parses_action_and_avoids_occupied_cells(self):
        obs = make_obs(own=(command_center(),
                            builder(details=(BUILD_EXTRACTOR, BUILD_FACTORY))))
        map_data = land_map(30)

        plan = plan_actions(obs, map_data, econ=2, army=0)

        self.assertEqual(len(plan), 1)
        command = plan[0]
        self.assertEqual(command["kind"], "build")
        self.assertEqual(command["building"], "landFactory")
        self.assertEqual(command["action"], "b_landFactory")
        self.assertEqual(command["builder_ids"], [2])
        self.assertEqual(command["footprint"], FOOT_FACTORY)

        x, y = command["x"], command["y"]
        self.assertIs(type(x), int)
        self.assertIs(type(y), int)
        self.assertTrue(0 <= x <= 30 - FOOT_FACTORY["w"])
        self.assertTrue(0 <= y <= 30 - FOOT_FACTORY["h"])
        placed = cells_of(x, y, FOOT_FACTORY)
        cc_cells = cells_of(9, 9, FOOT_CC)  # cc point (10, 10) + offset (-1, -1)
        self.assertFalse(placed & cc_cells)
        self.assertTrue(all(map_data["rows"][cy][cx] == "." for cx, cy in placed))

    def test_builder_with_several_actions_picks_the_requested_base(self):
        obs = make_obs(own=(command_center(),
                            builder(details=(BUILD_EXTRACTOR, BUILD_FACTORY,
                                             BUILD_TURRET))))
        map_data = land_map(30)

        plan = plan_actions(obs, map_data, econ=3, army=0)

        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0]["building"], "turretT1")
        self.assertEqual(plan[0]["action"], "b_turretT1")
        self.assertEqual(plan[0]["footprint"], FOOT_TURRET)

    def test_only_builders_sharing_the_action_are_batched(self):
        other_builder = builder(3, 12, 12, details=(BUILD_TURRET,))
        obs = make_obs(own=(command_center(),
                            builder(details=(BUILD_FACTORY,)),
                            other_builder))
        map_data = land_map(30)

        plan = plan_actions(obs, map_data, econ=2, army=0)

        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0]["builder_ids"], [2])  # id 3 lacks the factory action

    def test_unbuildable_terrain_is_avoided(self):
        # Everything left of column 14 is water; a turret needs a 3x3 land rect.
        rows = ["~" * 14 + "." * 10 for _ in range(24)]
        obs = make_obs(own=(command_center(), builder(details=(BUILD_TURRET,))))
        map_data = make_map(rows)

        plan = plan_actions(obs, map_data, econ=3, army=0)

        self.assertEqual(len(plan), 1)
        placed = cells_of(plan[0]["x"], plan[0]["y"], FOOT_TURRET)
        self.assertTrue(all(map_data["rows"][cy][cx] == "." for cx, cy in placed))

    def test_fully_unbuildable_map_returns_empty(self):
        rows = ["~" * 24 for _ in range(24)]
        obs = make_obs(own=(command_center(), builder(details=(BUILD_TURRET,))))
        map_data = make_map(rows)

        self.assertEqual(plan_actions(obs, map_data, econ=3, army=0), [])


class UpgradeTests(unittest.TestCase):
    def test_picks_lowest_tier_building_with_a_higher_action(self):
        obs = make_obs(own=(
            command_center(),
            make_unit(3, "extractorT1", 5, 5, domain="build", building=True,
                      footprint=FOOT_EXTRACTOR,
                      details=(UPGRADE_EXTRACTOR_T2, UPGRADE_EXTRACTOR_T3)),
            make_unit(4, "extractorT2", 8, 8, domain="build", building=True,
                      footprint=FOOT_EXTRACTOR,
                      details=(UPGRADE_EXTRACTOR_T3,)),
            # A tier-1 building without an upgrade action must not be chosen.
            make_unit(5, "extractorT1", 3, 3, domain="build", building=True,
                      footprint=FOOT_EXTRACTOR),
        ), funds=5000)

        plan = plan_actions(obs, {}, econ=4, army=0)

        self.assertEqual(len(plan), 1)
        command = plan[0]
        self.assertEqual(command["kind"], "upgrade")
        self.assertEqual(command["target_unit_id"], 3)
        self.assertEqual(command["building"], "extractorT2")
        self.assertEqual(command["action"], "up_extractorT2")
        self.assertEqual((command["x"], command["y"]), (5, 5))

    def test_saturated_extractor_request_upgrades_instead_of_idling(self):
        # Every pool next to the base already has an extractor: a "build
        # extractor" decision with credits in the bank must become the
        # extractor upgrade, not a no-op.
        rows = ["." * 24 for _ in range(24)]
        obs = make_obs(own=(
            command_center(),
            builder(2),
            make_unit(3, "extractorT1", 6, 6, domain="build", building=True,
                      footprint=FOOT_EXTRACTOR,
                      details=(UPGRADE_EXTRACTOR_T2,)),
            make_unit(4, "extractorT1", 7, 7, domain="build", building=True,
                      footprint=FOOT_EXTRACTOR,
                      details=(UPGRADE_EXTRACTOR_T2,)),
        ), funds=5000)
        map_data = make_map(rows, resources=((6, 6), (7, 7)))

        plan = plan_actions(obs, map_data, econ=1, army=1)

        upgrades = [command for command in plan
                    if command["kind"] == "upgrade"]
        self.assertTrue(upgrades, plan)
        self.assertEqual(upgrades[0]["building"], "extractorT2")
        self.assertFalse(any(command["kind"] == "build" for command in plan))

    def test_chooses_next_tier_not_a_far_tier(self):
        obs = make_obs(own=(
            command_center(),
            make_unit(3, "extractorT1", 5, 5, domain="build", building=True,
                      footprint=FOOT_EXTRACTOR,
                      details=(UPGRADE_EXTRACTOR_T3, UPGRADE_EXTRACTOR_T2)),
        ), funds=5000)

        plan = plan_actions(obs, {}, econ=4, army=0)

        self.assertEqual(plan[0]["building"], "extractorT2")
        self.assertEqual(plan[0]["action"], "up_extractorT2")

    def test_banks_for_the_extractor_upgrade_before_buying_units(self):
        # 1v1zt: factories spent every credit and the match ended after one
        # T2 upgrade.  From 60% of the price the planner holds the reserve.
        obs = make_obs(own=(
            command_center(),
            builder(2),
            builder(3),
            make_unit(4, "extractorT1", 5, 5, domain="build", building=True,
                      footprint=FOOT_EXTRACTOR,
                      details=(UPGRADE_EXTRACTOR_T2,)),
            factory(5, 20, 20, details=(TRAIN_TANK,)),
        ), funds=900)

        plan = plan_actions(obs, {}, econ=4, army=1)

        self.assertEqual([c["kind"] for c in plan], [])

    def test_afforded_upgrade_and_production_run_together(self):
        obs = make_obs(own=(
            command_center(),
            builder(2),
            builder(3),
            make_unit(4, "extractorT1", 5, 5, domain="build", building=True,
                      footprint=FOOT_EXTRACTOR,
                      details=(UPGRADE_EXTRACTOR_T2,)),
            factory(5, 20, 20, details=(TRAIN_TANK,)),
        ), funds=1400)

        plan = plan_actions(obs, {}, econ=4, army=1)

        kinds = sorted(c["kind"] for c in plan)
        self.assertEqual(kinds, ["train", "upgrade"])

    def test_factory_upgrade_action_is_resolved_from_observation(self):
        obs = make_obs(own=(
            command_center(),
            factory(7, 20, 20, details=(UPGRADE_FACTORY_T2,)),
        ))

        plan = plan_actions(obs, {}, econ=5, army=0)

        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0]["building"], "landFactoryT2")
        self.assertEqual(plan[0]["action"], "up_landFactoryT2")
        self.assertEqual(plan[0]["target_unit_id"], 7)

    def test_banks_for_a_t3_upgrade_too(self):
        # The literal 1400 gate meant a T3 was never banked: the factories
        # spent every credit and the 4000 click never happened.
        obs = make_obs(own=(
            command_center(),
            builder(2),
            builder(3),
            make_unit(4, "extractorT2", 5, 5, domain="build", building=True,
                      footprint=FOOT_EXTRACTOR,
                      details=(UPGRADE_EXTRACTOR_T3,)),
            factory(5, 20, 20, details=(TRAIN_TANK,)),
        ), funds=1500)

        plan = plan_actions(obs, {}, econ=4, army=0, produce=1)

        self.assertEqual(plan, [])

    def test_building_without_higher_tier_is_not_upgraded(self):
        obs = make_obs(own=(
            command_center(),
            make_unit(3, "extractorT3", 5, 5, domain="build", building=True,
                      footprint=FOOT_EXTRACTOR,
                      details=(UPGRADE_EXTRACTOR_T3,)),
        ))

        self.assertEqual(plan_actions(obs, {}, econ=4, army=0), [])


class TrainTests(unittest.TestCase):
    def test_train_tank_on_every_idle_factory(self):
        obs = make_obs(own=(
            command_center(),
            factory(5, 20, 20, details=(TRAIN_TANK, TRAIN_ARTILLERY)),
            factory(6, 25, 25, details=(TRAIN_TANK,)),
        ))

        plan = plan_actions(obs, {}, econ=0, army=1)

        self.assertEqual([command["kind"] for command in plan], ["train", "train"])
        self.assertEqual([command["factory"] for command in plan], [5, 6])
        self.assertEqual([command["unit_type"] for command in plan], ["c_tank", "c_tank"])
        self.assertEqual([command["action"] for command in plan], ["u_c_tank", "u_c_tank"])

    def test_tank_choice_trains_the_aa_hull_when_air_is_visible(self):
        air = make_unit(9, "lightGunship", 30, 30, domain="air")
        obs = make_obs(own=(
            command_center(),
            factory(5, 20, 20, details=(TRAIN_TANK, TRAIN_AA)),
        ), enemies=(air,))

        plan = plan_actions(obs, {}, econ=0, army=1)

        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0]["kind"], "train")
        self.assertEqual(plan[0]["unit_type"], "hoverTank")
        self.assertEqual(plan[0]["action"], "u_aa")

    def test_without_air_the_plain_tank_is_still_chosen(self):
        ground = make_unit(9, "c_tank", 30, 30)
        obs = make_obs(own=(
            command_center(),
            factory(5, 20, 20, details=(TRAIN_TANK, TRAIN_AA)),
        ), enemies=(ground,))

        plan = plan_actions(obs, {}, econ=0, army=1)

        self.assertEqual(plan[0]["unit_type"], "c_tank")
        self.assertEqual(plan[0]["action"], "u_c_tank")

    def test_falls_back_to_the_tank_when_the_factory_has_no_aa_hull(self):
        air = make_unit(9, "lightGunship", 30, 30, domain="air")
        obs = make_obs(own=(
            command_center(),
            factory(5, 20, 20, details=(TRAIN_TANK,)),
        ), enemies=(air,))

        plan = plan_actions(obs, {}, econ=0, army=1)

        self.assertEqual(plan[0]["unit_type"], "c_tank")

    def test_air_brings_one_aa_hull_even_when_the_policy_asks_nothing(self):
        air = make_unit(9, "lightGunship", 30, 30, domain="air")
        obs = make_obs(own=(
            command_center(),
            factory(5, 20, 20, details=(TRAIN_TANK, TRAIN_AA)),
        ), enemies=(air,))

        plan = plan_actions(obs, {}, econ=0, army=0)

        trains = [c for c in plan if c["kind"] == "train"]
        self.assertEqual(len(trains), 1)
        self.assertEqual(trains[0]["unit_type"], "hoverTank")

    def test_a_second_aa_hull_is_not_queued(self):
        air = make_unit(9, "lightGunship", 30, 30, domain="air")
        aa = make_unit(4, "hoverTank", 15, 15)
        obs = make_obs(own=(
            command_center(),
            factory(5, 20, 20, details=(TRAIN_TANK, TRAIN_AA)),
            aa,
        ), enemies=(air,))

        plan = plan_actions(obs, {}, econ=0, army=0)

        self.assertEqual([c for c in plan if c["kind"] == "train"], [])

    def test_an_aa_hull_already_in_the_queue_counts(self):
        air = make_unit(9, "lightGunship", 30, 30, domain="air")
        obs = make_obs(own=(
            command_center(),
            factory(5, 20, 20, details=(TRAIN_AA,),
                    queue=({"unit_type": "hoverTank"},)),
        ), enemies=(air,))

        plan = plan_actions(obs, {}, econ=0, army=0)

        self.assertEqual([c for c in plan if c["kind"] == "train"], [])

    def test_train_artillery(self):
        obs = make_obs(own=(
            command_center(),
            factory(5, 20, 20, details=(TRAIN_TANK, TRAIN_ARTILLERY)),
        ))

        plan = plan_actions(obs, {}, econ=0, army=2)

        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0]["unit_type"], "c_artillery")
        self.assertEqual(plan[0]["action"], "u_c_artillery")

    def test_busy_or_incomplete_factories_are_skipped(self):
        obs = make_obs(own=(
            command_center(),
            factory(5, 20, 20, details=(TRAIN_TANK,)),
            factory(6, 25, 25, details=(TRAIN_TANK,), queue=({"action": "u_c_tank"},)),
            factory(7, 30, 30, details=(TRAIN_TANK,), progress=0.5),
        ))

        plan = plan_actions(obs, {}, econ=0, army=1)

        self.assertEqual([command["factory"] for command in plan], [5])


class RichIdleTests(unittest.TestCase):
    """A rich state must not leave every factory idle."""

    def _obs(self, funds):
        return make_obs(own=(
            command_center(),
            builder(2),
            builder(3),
            factory(5, 20, 20, details=(TRAIN_TANK,)),
        ), funds=funds)

    def test_rich_idle_factories_still_produce_when_the_head_says_none(self):
        # Hills 240-440 s: produce head said "none" with 10-14k credits.
        plan = plan_actions(self._obs(2000), {}, econ=0, army=0, produce=0)

        self.assertTrue(any(c["kind"] == "train" for c in plan), plan)

    def test_poor_factories_are_not_overridden(self):
        plan = plan_actions(self._obs(400), {}, econ=0, army=0, produce=0)

        self.assertFalse(any(c["kind"] == "train" for c in plan), plan)


class FactoryCapTests(unittest.TestCase):
    """The econ head must not build an endless line of land factories."""

    def _obs(self, factories, funds=5000):
        return make_obs(own=(command_center(), builder(2), *factories),
                        funds=funds)

    def test_a_fifth_land_factory_is_not_built(self):
        obs = self._obs(tuple(factory(uid, 20, 20 + 4 * uid)
                              for uid in range(5, 9)))

        plan = plan_actions(obs, {}, econ=2, army=0)

        self.assertFalse(any(c.get("building") == "landFactory" for c in plan),
                         plan)

    def test_pending_factory_sites_count_toward_the_cap(self):
        obs = self._obs(tuple(factory(uid, 20, 20 + 4 * uid)
                              for uid in range(5, 8)))

        plan = plan_actions(obs, {}, econ=2, army=0,
                            pending_buildings=["landFactory"])

        self.assertFalse(any(c.get("building") == "landFactory" for c in plan),
                         plan)


class ProduceTests(unittest.TestCase):
    """Production is its own decision: stance 0/3/4 must not stop factories.

    The distilled built-in AI attacks 86% of the time while its queues are
    continuously full.  Folding both into one label left the student choosing
    "nothing" whenever its own army was empty, so three factories stood idle
    at 95 s in its first real 2v2.
    """

    def _obs(self):
        return make_obs(own=(
            command_center(),
            factory(5, 20, 20, details=(TRAIN_TANK, TRAIN_ARTILLERY)),
        ))

    def test_produce_trains_while_the_stance_says_nothing(self):
        plan = plan_actions(self._obs(), {}, econ=0, army=0, produce=1)
        trains = [c for c in plan if c["kind"] == "train"]
        self.assertEqual(len(trains), 1)
        self.assertEqual(trains[0]["unit_type"], "c_tank")

    def test_produce_keeps_production_during_an_attack(self):
        plan = plan_actions(self._obs(), {}, econ=0, army=3, produce=2,
                            enemy_hint=(90, 20))
        trains = [c for c in plan if c["kind"] == "train"]
        self.assertEqual(trains[0]["unit_type"], "c_artillery")

    def test_produce_zero_leaves_the_factories_idle(self):
        plan = plan_actions(self._obs(), {}, econ=0, army=3, produce=0,
                            enemy_hint=(90, 20))
        self.assertEqual([c for c in plan if c["kind"] == "train"], [])

    def test_none_keeps_the_simulator_behaviour(self):
        plan = plan_actions(self._obs(), {}, econ=0, army=1)
        self.assertEqual([c["kind"] for c in plan], ["train"])


class ArmyTests(unittest.TestCase):
    def test_attack_prefers_enemy_command_center_and_same_ids(self):
        own = (
            command_center(),
            make_unit(2, "c_tank", 12, 12),
            make_unit(3, "c_artillery", 13, 13),
            builder(4, 14, 14),
            factory(5, 15, 15),
        )
        enemies = (
            factory(90, 20, 20),
            command_center(91, 30, 30),
            make_unit(92, "c_tank", 40, 40),
        )
        obs = make_obs(own=own, enemies=enemies)

        plan = plan_actions(obs, {}, econ=0, army=3)

        # Attack still spends the idle factory: moving the army must not stop
        # production (measured in 1v1zd, a long defense idled three factories
        # while 2.6k credits piled up).
        self.assertEqual([command["kind"] for command in plan],
                         ["train", "delegate", "move"])
        self.assertEqual(plan[1]["unit_ids"], [2, 3])
        self.assertEqual((plan[2]["x"], plan[2]["y"]), (30, 30))

    def test_attack_uses_last_enemy_building_without_a_command_center(self):
        own = (command_center(), make_unit(2, "c_tank", 12, 12))
        enemies = (
            factory(90, 20, 20),
            make_unit(91, "turretT1", 25, 25, domain="build", building=True,
                      footprint=FOOT_TURRET),
        )
        obs = make_obs(own=own, enemies=enemies)

        plan = plan_actions(obs, {}, econ=0, army=3)

        self.assertEqual((plan[-1]["x"], plan[-1]["y"]), (25, 25))

    def test_attack_falls_back_to_average_enemy_position(self):
        own = (command_center(), make_unit(2, "c_tank", 12, 12))
        enemies = (
            make_unit(90, "c_tank", 10, 20),
            make_unit(91, "c_artillery", 20, 30),
        )
        obs = make_obs(own=own, enemies=enemies)

        plan = plan_actions(obs, {}, econ=0, army=3)

        self.assertEqual([command["kind"] for command in plan], ["delegate", "move"])
        self.assertEqual((plan[1]["x"], plan[1]["y"]), (15, 25))

class KiteTests(unittest.TestCase):
    """Outranged units step out of reach; everything else keeps pushing."""

    def test_an_outranged_tank_steps_back_while_the_rest_push(self):
        own = (command_center(1, 10, 10),
               make_unit(2, "c_tank", 40, 40),
               make_unit(3, "c_artillery", 20, 20))
        enemies = (make_unit(90, "c_artillery", 52, 40),)
        plan = plan_actions(make_obs(own=own, enemies=enemies), {},
                            econ=0, army=3)

        moves = {tuple(c["unit_ids"]): (c["x"], c["y"])
                 for c in plan if c["kind"] == "move"}
        # c_artillery reaches 14.5 cells, our c_tank 6.5: the tank steps out
        # to just beyond the shelling radius instead of walking into it.
        self.assertIn((2,), moves)
        x, y = moves[(2,)]
        self.assertGreaterEqual(((x - 52) ** 2 + (y - 40) ** 2) ** 0.5, 16.0)
        # Our own artillery is not outranged, so it advances on the enemy.
        self.assertEqual(moves[(3,)], (52, 40))

    def test_equal_range_units_keep_pushing_together(self):
        own = (command_center(1, 10, 10), make_unit(2, "c_tank", 40, 40))
        enemies = (make_unit(90, "c_tank", 44, 40),)
        plan = plan_actions(make_obs(own=own, enemies=enemies), {},
                            econ=0, army=3)

        self.assertEqual([c["kind"] for c in plan], ["delegate", "move"])
        self.assertEqual(plan[-1]["unit_ids"], [2])
        self.assertEqual((plan[-1]["x"], plan[-1]["y"]), (44, 40))

    def test_our_artillery_keeps_its_reach_advantage(self):
        own = (command_center(1, 10, 10), make_unit(2, "c_artillery", 40, 40))
        enemies = (make_unit(90, "c_tank", 48, 40),)
        plan = plan_actions(make_obs(own=own, enemies=enemies), {},
                            econ=0, army=3)

        self.assertEqual([c["kind"] for c in plan], ["delegate", "move"])
        self.assertEqual((plan[-1]["x"], plan[-1]["y"]), (48, 40))

    def test_defend_moves_mobile_units_to_own_command_center(self):
        own = (
            command_center(1, 10, 10),
            make_unit(2, "c_tank", 30, 30),
            builder(3, 31, 31),
            factory(4, 32, 32),
        )
        obs = make_obs(own=own)

        plan = plan_actions(obs, {}, econ=0, army=4)

        self.assertEqual([command["kind"] for command in plan],
                         ["train", "delegate", "move"])
        self.assertEqual(plan[1]["unit_ids"], [2])
        self.assertEqual(plan[2]["unit_ids"], [2])
        self.assertEqual((plan[2]["x"], plan[2]["y"]), (10, 10))

    def test_defend_attacks_a_forward_enemy_building(self):
        # 1v1zi: the AI put a factory and an AA turret 20-30 cells from our
        # base by 135 s; holding the post let it kill both extractors.
        creep = make_unit(91, "landFactory", 30, 20, domain="build",
                          building=True, footprint=FOOT_FACTORY)
        own = [command_center(1, 10, 10)]
        own += [make_unit(2 + i, "c_tank", 12 + i, 12) for i in range(6)]
        obs = make_obs(own=tuple(own), enemies=(creep,))

        plan = plan_actions(obs, {}, econ=0, army=4)

        moves = [command for command in plan if command["kind"] == "move"]
        self.assertEqual([command["kind"] for command in plan],
                         ["delegate", "move"])
        self.assertEqual((moves[0]["x"], moves[0]["y"]), (30, 20))

    def test_defend_keeps_the_artillery_share_in_production(self):
        # Two tanks and no artillery: the next unit queued while defending
        # must be the artillery half of the 1:1 mix.
        own = (
            command_center(1, 10, 10),
            make_unit(2, "c_tank", 12, 12),
            make_unit(3, "c_tank", 13, 13),
            factory(4, 14, 14, details=(TRAIN_TANK, TRAIN_ARTILLERY)),
        )
        obs = make_obs(own=own)

        plan = plan_actions(obs, {}, econ=0, army=4)

        trains = [command for command in plan if command["kind"] == "train"]
        self.assertEqual(len(trains), 1)
        self.assertEqual(trains[0]["unit_type"], "c_artillery")

    def test_air_threat_keeps_production_on_the_aa_hull(self):
        # 1v1zh: the AI's air wave (240 s) shredded a tank/artillery army
        # that could not shoot up at all; the one hover tank survived.  With
        # air in sight the mix keeps asking for the AA-capable hull.
        air = make_unit(9, "lightGunship", 30, 30, domain="air")
        own = (
            command_center(1, 10, 10),
            make_unit(2, "c_tank", 12, 12),
            make_unit(3, "c_artillery", 13, 13),
            factory(4, 14, 14,
                    details=(TRAIN_TANK, TRAIN_ARTILLERY, TRAIN_AA)),
        )
        obs = make_obs(own=own, enemies=(air,))

        plan = plan_actions(obs, {}, econ=0, army=4)

        trains = [command for command in plan if command["kind"] == "train"]
        self.assertEqual(len(trains), 1)
        self.assertEqual(trains[0]["unit_type"], "hoverTank")

    def test_only_one_factory_swaps_to_the_aa_hull(self):
        # 1v1zq: every factory swapped to the 150-hp hover tank, the army was
        # three glass hulls and no tanks at 175 s, and the AI's ground hover
        # tanks killed all three.  One factory covers the AA gap; the others
        # keep the ground mix.
        air = make_unit(9, "lightGunship", 30, 30, domain="air")
        own = (
            command_center(1, 10, 10),
            factory(4, 14, 14, details=(TRAIN_TANK, TRAIN_ARTILLERY, TRAIN_AA)),
            factory(5, 20, 14, details=(TRAIN_TANK, TRAIN_ARTILLERY, TRAIN_AA)),
        )
        obs = make_obs(own=own, enemies=(air,))

        plan = plan_actions(obs, {}, econ=0, army=4)

        trains = [command for command in plan if command["kind"] == "train"]
        types = sorted(command["unit_type"] for command in trains)
        self.assertEqual(types, ["c_tank", "hoverTank"])

    def test_two_aa_hulls_are_enough(self):
        air = make_unit(9, "lightGunship", 30, 30, domain="air")
        own = (
            command_center(1, 10, 10),
            make_unit(2, "hoverTank", 12, 12),
            make_unit(3, "hoverTank", 13, 13),
            factory(4, 14, 14, details=(TRAIN_TANK, TRAIN_ARTILLERY, TRAIN_AA)),
        )
        obs = make_obs(own=own, enemies=(air,))

        plan = plan_actions(obs, {}, econ=0, army=4)

        trains = [command for command in plan if command["kind"] == "train"]
        # With the two-hull AA gap closed the factory goes back to the ground
        # mix.  Hover hulls classify as tanks, so the mix asks for artillery.
        self.assertEqual([c["unit_type"] for c in trains], ["c_artillery"])

    def test_air_does_not_stop_the_defence_movement(self):
        # Air is visible but every factory is busy, so no AA hull can be
        # queued this decision; the army still has to hold the post.
        air = make_unit(9, "lightGunship", 30, 30, domain="air")
        own = (
            command_center(1, 10, 10),
            make_unit(2, "c_tank", 20, 20),
            factory(4, 14, 14, queue=({"action": "u_c_tank"},)),
        )
        obs = make_obs(own=own, enemies=(air,))

        plan = plan_actions(obs, {}, econ=0, army=4)

        moves = [command for command in plan if command["kind"] == "move"]
        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0]["unit_ids"], [2])

    def test_air_threat_holds_the_army_under_the_aa_turret(self):
        # 1v1zh: the air wave wiped the tank army at the forward pool while
        # the base AA tower was 30+ cells away and never fired.
        own = (
            command_center(1, 10, 10),
            make_unit(2, "c_tank", 40, 40),
            make_unit(7, "c_antiAirTurret", 14, 10, domain="build",
                      building=True, footprint=FOOT_TURRET),
            make_unit(8, "extractorT1", 40, 40, domain="build",
                      building=True, footprint=FOOT_EXTRACTOR),
        )
        air = make_unit(9, "lightGunship", 42, 42, domain="air")
        obs = make_obs(own=own, enemies=(air,))

        plan = plan_actions(obs, {}, econ=0, army=4)

        moves = [command for command in plan if command["kind"] == "move"]
        self.assertEqual((moves[0]["x"], moves[0]["y"]), (14, 10))

    def test_defence_engages_an_artillery_shelling_from_out_of_range(self):
        # 1v1zo: two c_artillery sat 18 cells from the home army and shelled
        # the home extractor to zero at 313 s; 14 units stood at a fixed post.
        own = [command_center(1, 10, 10),
               make_unit(21, "extractorT1", 10, 42, domain="build",
                         building=True, footprint=FOOT_EXTRACTOR)]
        own += [make_unit(2 + i, "c_tank", 12 + i, 12) for i in range(6)]
        guns = (make_unit(90, "c_artillery", 28, 42),
                make_unit(91, "c_artillery", 27, 40))
        obs = make_obs(own=tuple(own), enemies=guns)

        plan = plan_actions(obs, {}, econ=0, army=4)

        moves = [command for command in plan if command["kind"] == "move"]
        self.assertEqual((moves[0]["x"], moves[0]["y"]), (27, 40))

    def test_defence_does_not_charge_a_nearby_tank(self):
        # A tank closes in by itself; walking at a visible tank while the
        # rest of the AI blob is in the fog is how 1v1zh lost eight tanks.
        own = [command_center(1, 10, 10),
               make_unit(21, "extractorT1", 10, 42, domain="build",
                         building=True, footprint=FOOT_EXTRACTOR)]
        own += [make_unit(2 + i, "c_tank", 12 + i, 12) for i in range(6)]
        obs = make_obs(own=tuple(own),
                       enemies=(make_unit(90, "c_tank", 28, 42),))

        plan = plan_actions(obs, {}, econ=0, army=4)

        moves = [command for command in plan if command["kind"] == "move"]
        self.assertEqual((moves[0]["x"], moves[0]["y"]), (10, 42))

    def test_defence_does_not_chase_artillery_far_from_the_post(self):
        # 30 cells out is not a threat to the post; hold position.
        own = [command_center(1, 10, 10),
               make_unit(21, "extractorT1", 10, 42, domain="build",
                         building=True, footprint=FOOT_EXTRACTOR)]
        own += [make_unit(2 + i, "c_tank", 12 + i, 12) for i in range(6)]
        guns = (make_unit(90, "c_artillery", 38, 42),)
        obs = make_obs(own=tuple(own), enemies=guns)

        plan = plan_actions(obs, {}, econ=0, army=4)

        moves = [command for command in plan if command["kind"] == "move"]
        self.assertEqual((moves[0]["x"], moves[0]["y"]), (10, 42))

    def test_air_still_holds_the_army_under_the_home_aa(self):
        # 1v1zq tried the opposite (three hover tanks carry their own AA) and
        # the army died at the forward post within 25 s, like 1v1zh.
        own = [command_center(1, 10, 10),
               make_unit(7, "c_antiAirTurret", 14, 10, domain="build",
                         building=True, footprint=FOOT_TURRET),
               make_unit(21, "extractorT1", 10, 42, domain="build",
                         building=True, footprint=FOOT_EXTRACTOR)]
        own += [make_unit(2 + i, "c_tank", 12 + i, 12) for i in range(3)]
        own += [make_unit(10 + i, "hoverTank", 12 + i, 14)
                for i in range(3)]
        air = make_unit(90, "c_helicopter", 30, 42, domain="air")
        obs = make_obs(own=tuple(own), enemies=(air,))

        plan = plan_actions(obs, {}, econ=0, army=4)

        moves = [command for command in plan if command["kind"] == "move"]
        self.assertEqual((moves[0]["x"], moves[0]["y"]), (14, 10))

    def test_being_outnumbered_falls_back_to_the_turret_line(self):
        # 1v1zh lost eight tanks in 45 s holding the forward pool against a
        # blob twice their size; fall back under the turrets instead.
        own = [
            command_center(1, 10, 10),
            make_unit(20, "c_turret_t1", 13, 10, domain="build",
                      building=True, footprint=FOOT_TURRET),
            make_unit(21, "extractorT1", 10, 42, domain="build",
                      building=True, footprint=FOOT_EXTRACTOR),
        ]
        own += [make_unit(2 + i, "c_tank", 42 + i, 42) for i in range(3)]
        enemies = tuple(make_unit(90 + i, "c_tank", 45 + i, 40)
                        for i in range(8))
        obs = make_obs(own=tuple(own), enemies=enemies)

        plan = plan_actions(obs, {}, econ=0, army=4)

        moves = [command for command in plan if command["kind"] == "move"]
        self.assertEqual((moves[0]["x"], moves[0]["y"]), (13, 10))

    def test_defence_raids_an_enemy_extractor_beside_the_post(self):
        # After the AI takes a contested pool it puts an extractor on it, a
        # few cells from our post; that is the only economy damage available.
        own = [command_center(1, 10, 10),
               make_unit(21, "extractorT1", 10, 42, domain="build",
                         building=True, footprint=FOOT_EXTRACTOR)]
        own += [make_unit(2 + i, "c_tank", 12 + i, 12) for i in range(6)]
        raid = make_unit(91, "extractorT1", 28, 42, domain="build",
                         building=True, footprint=FOOT_EXTRACTOR)
        obs = make_obs(own=tuple(own), enemies=(raid,))

        plan = plan_actions(obs, {}, econ=0, army=4)

        moves = [command for command in plan if command["kind"] == "move"]
        self.assertEqual((moves[0]["x"], moves[0]["y"]), (28, 42))

    def test_defence_does_not_raid_while_outnumbered(self):
        own = [command_center(1, 10, 10),
               make_unit(20, "c_turret_t1", 13, 10, domain="build",
                         building=True, footprint=FOOT_TURRET),
               make_unit(21, "extractorT1", 10, 42, domain="build",
                         building=True, footprint=FOOT_EXTRACTOR)]
        own += [make_unit(2 + i, "c_tank", 12 + i, 12) for i in range(6)]
        raid = make_unit(91, "extractorT1", 28, 42, domain="build",
                         building=True, footprint=FOOT_EXTRACTOR)
        blob = tuple(make_unit(100 + i, "c_tank", 30 + i, 44)
                     for i in range(14))
        obs = make_obs(own=tuple(own), enemies=(raid,) + blob)

        plan = plan_actions(obs, {}, econ=0, army=4)

        # Outnumbered 14:6: fall back to the turret line, not to the raid.
        moves = [command for command in plan if command["kind"] == "move"]
        self.assertEqual((moves[0]["x"], moves[0]["y"]), (13, 10))

    def test_defence_does_not_attack_a_turret_beside_the_post(self):
        own = [command_center(1, 10, 10),
               make_unit(21, "extractorT1", 10, 42, domain="build",
                         building=True, footprint=FOOT_EXTRACTOR)]
        own += [make_unit(2 + i, "c_tank", 12 + i, 12) for i in range(6)]
        turret = make_unit(91, "c_turret_t1", 28, 42, domain="build",
                           building=True, footprint=FOOT_TURRET)
        obs = make_obs(own=tuple(own), enemies=(turret,))

        plan = plan_actions(obs, {}, econ=0, army=4)

        moves = [command for command in plan if command["kind"] == "move"]
        self.assertEqual((moves[0]["x"], moves[0]["y"]), (10, 42))

    def test_defence_covers_a_builder_walking_to_a_far_site(self):
        # 1v1zo: the only idle builder was sent to the 55-cell pool three
        # times and died alone ("builders died far from base") while the army
        # held a post a few cells short.  The army should hold the new site.
        own = [command_center(1, 10, 10),
               builder(2, 11, 11, details=(BUILD_EXTRACTOR,))]
        own += [make_unit(3 + i, "c_tank", 12 + i, 12) for i in range(6)]
        obs = make_obs(own=tuple(own))
        world = land_map(60, resources=((10, 45),))

        plan = plan_actions(obs, world, econ=1, army=4)

        builds = [c for c in plan if c["kind"] == "build"]
        self.assertEqual((builds[0]["x"], builds[0]["y"]), (10, 45))
        moves = [command for command in plan if command["kind"] == "move"]
        self.assertEqual((moves[0]["x"], moves[0]["y"]), (10, 45))

    def test_defence_keeps_covering_the_pending_far_site(self):
        # The far site is submitted once, then the runner reserves its cells,
        # so the next decisions plan no build of their own.  The army must
        # still stand at the site while it is going up, not march back home.
        own = [command_center(1, 10, 10)]
        own += [make_unit(3 + i, "c_tank", 12 + i, 12) for i in range(6)]
        obs = make_obs(own=tuple(own))
        world = land_map(60, resources=((10, 45),))

        plan = plan_actions(obs, world, econ=0, army=4,
                            pending_cells={(10, 45)})

        moves = [command for command in plan if command["kind"] == "move"]
        self.assertEqual((moves[0]["x"], moves[0]["y"]), (10, 45))

    def test_defence_ignores_a_pending_site_next_to_the_base(self):
        own = [command_center(1, 10, 10)]
        own += [make_unit(3 + i, "c_tank", 12 + i, 12) for i in range(6)]
        obs = make_obs(own=tuple(own))
        world = land_map(40)

        plan = plan_actions(obs, world, econ=0, army=4,
                            pending_cells={(10, 18)})

        moves = [command for command in plan if command["kind"] == "move"]
        self.assertEqual((moves[0]["x"], moves[0]["y"]), (10, 10))

    def test_defence_does_not_walk_off_to_a_near_site(self):
        # Ten cells out is inside the defended ring; the army stays home.
        own = [command_center(1, 10, 10),
               builder(2, 11, 11, details=(BUILD_EXTRACTOR,))]
        own += [make_unit(3 + i, "c_tank", 12 + i, 12) for i in range(6)]
        obs = make_obs(own=tuple(own))
        world = land_map(40, resources=((10, 20),))

        plan = plan_actions(obs, world, econ=1, army=4)

        moves = [command for command in plan if command["kind"] == "move"]
        self.assertEqual((moves[0]["x"], moves[0]["y"]), (10, 10))

    def test_outnumbered_defence_does_not_escort_the_far_builder(self):
        # Escorting is a trade at the new site; with a 2:1 blob on the field
        # the army falls back to the turret line instead.
        own = [command_center(1, 10, 10),
               make_unit(20, "c_turret_t1", 13, 10, domain="build",
                         building=True, footprint=FOOT_TURRET),
               builder(2, 11, 11, details=(BUILD_EXTRACTOR,))]
        own += [make_unit(3 + i, "c_tank", 12 + i, 12) for i in range(6)]
        blob = tuple(make_unit(100 + i, "c_tank", 30 + i, 44)
                     for i in range(14))
        obs = make_obs(own=tuple(own), enemies=blob)
        world = land_map(60, resources=((10, 45),))

        plan = plan_actions(obs, world, econ=1, army=4)

        moves = [command for command in plan if command["kind"] == "move"]
        self.assertEqual((moves[0]["x"], moves[0]["y"]), (13, 10))

    def test_attack_does_not_train_without_an_idle_factory(self):
        own = (
            command_center(1, 10, 10),
            make_unit(2, "c_tank", 12, 12),
            factory(4, 14, 14, queue=({"action": "u_c_tank"},)),
        )
        enemies = (command_center(91, 30, 30),)
        obs = make_obs(own=own, enemies=enemies)

        plan = plan_actions(obs, {}, econ=0, army=3)

        self.assertEqual([command["kind"] for command in plan],
                         ["delegate", "move"])

    def test_defend_keeps_the_artillery_behind_the_post(self):
        # Artillery (range 290) outranges every ground attacker but dies fast
        # if it stands on the front line; 1v1zf lost five of them at the choke.
        own = (
            command_center(1, 10, 10),
            make_unit(2, "c_tank", 30, 30),
            make_unit(3, "c_artillery", 30, 31),
            make_unit(4, "extractorT1", 10, 32, domain="build",
                      building=True, footprint=FOOT_EXTRACTOR),
        )
        obs = make_obs(own=own)

        plan = plan_actions(obs, {}, econ=0, army=4)

        moves = {tuple(command["unit_ids"]): (command["x"], command["y"])
                 for command in plan if command["kind"] == "move"}
        self.assertEqual(moves, {(2,): (10, 32), (3,): (10, 28)})

    def test_attack_without_visible_enemies_sends_nothing(self):
        obs = make_obs(own=(command_center(), make_unit(2, "c_tank", 12, 12)))

        self.assertEqual(plan_actions(obs, {}, econ=0, army=3), [])

    def test_attack_heads_to_the_last_known_enemy_position(self):
        # Client fog: the enemy base was seen earlier, nothing is in sight now.
        obs = make_obs(own=(command_center(), make_unit(2, "c_tank", 12, 12)))

        plan = plan_actions(obs, {}, econ=0, army=3, enemy_hint=(60, 40))

        self.assertEqual([command["kind"] for command in plan], ["delegate", "move"])
        self.assertEqual((plan[1]["x"], plan[1]["y"]), (60, 40))

    def test_malformed_enemy_hint_is_ignored(self):
        obs = make_obs(own=(command_center(), make_unit(2, "c_tank", 12, 12)))

        self.assertEqual(
            plan_actions(obs, {}, econ=0, army=3, enemy_hint=("x", None)), [])

    def test_defend_without_own_command_center_sends_nothing(self):
        obs = make_obs(own=(make_unit(2, "c_tank", 12, 12),))

        self.assertEqual(plan_actions(obs, {}, econ=0, army=4), [])


class ForwardExpansionTests(unittest.TestCase):
    """Turret creep onto a contested pool just outside the safe radius."""

    def own(self, tanks=0, turret_at=None):
        own = [command_center(x=30, y=30),
               builder(x=31, y=31, details=(BUILD_EXTRACTOR, BUILD_TURRET))]
        own += [make_unit(10 + i, "c_tank", 12 + i, 12) for i in range(tanks)]
        if turret_at:
            own.append(make_unit(70, "c_turret_t1", *turret_at, domain="build",
                                 building=True, footprint=FOOT_TURRET))
        return tuple(own)

    def test_a_covered_pool_can_be_used_beyond_the_safe_radius(self):
        obs = make_obs(own=self.own(turret_at=(31, 84)))
        map_data = land_map(110, resources=[(30, 86)])  # 56 cells out

        plan = plan_actions(obs, map_data, econ=1, army=0)

        builds = [c for c in plan if c["kind"] == "build"]
        self.assertEqual(len(builds), 1, plan)
        self.assertEqual(builds[0]["building"], "extractorT1")

    def test_an_uncovered_far_pool_is_still_skipped(self):
        obs = make_obs(own=self.own(), game_s=300)
        map_data = land_map(110, resources=[(30, 86)])

        plan = plan_actions(obs, map_data, econ=1, army=0)

        self.assertFalse(any(c.get("building") == "extractorT1" for c in plan),
                         plan)

    def test_a_turret_creeps_toward_the_contested_pool_with_an_army(self):
        obs = make_obs(own=self.own(tanks=8), game_s=300)
        map_data = land_map(110, resources=[(30, 86)])

        plan = plan_actions(obs, map_data, econ=3, army=0)

        builds = [c for c in plan if c["kind"] == "build"]
        self.assertEqual(len(builds), 1, plan)
        self.assertEqual(builds[0]["building"], "turretT1")
        self.assertGreater(builds[0]["y"], 70, plan)

    def test_the_forward_builder_gets_an_escort(self):
        obs = make_obs(own=self.own(tanks=8), game_s=300)
        map_data = land_map(110, resources=[(30, 86)])

        plan = plan_actions(obs, map_data, econ=3, army=0)

        moves = [c for c in plan if c["kind"] == "move"]
        self.assertEqual(len(moves), 1, plan)
        self.assertEqual(len(moves[0]["unit_ids"]), 4, plan)

    def test_without_an_army_the_turret_stays_home(self):
        obs = make_obs(own=self.own(tanks=5), game_s=300)
        map_data = land_map(110, resources=[(30, 86)])

        plan = plan_actions(obs, map_data, econ=3, army=0)

        builds = [c for c in plan if c["kind"] == "build"]
        self.assertEqual(len(builds), 1, plan)
        self.assertLessEqual(abs(builds[0]["x"] - 30) + abs(builds[0]["y"] - 30),
                             16, plan)
        self.assertFalse(any(c["kind"] == "move" for c in plan), plan)


class ChokeTurretTests(unittest.TestCase):
    """A turret covers the 39-cell extractor (the Dire_Straight choke)."""

    def own(self, extractor_at=None, turret_at=None, tanks=8):
        own = [command_center(x=30, y=30),
               builder(x=31, y=31, details=(BUILD_EXTRACTOR, BUILD_TURRET))]
        if extractor_at:
            own.append(make_unit(70, "extractorT1", *extractor_at,
                                 domain="build", building=True,
                                 footprint=FOOT_EXTRACTOR))
        if turret_at:
            own.append(make_unit(71, "c_turret_t1", *turret_at, domain="build",
                                 building=True, footprint=FOOT_TURRET))
        own += [make_unit(10 + i, "c_tank", 32 + i, 32) for i in range(tanks)]
        return tuple(own)

    def test_turret_goes_beside_the_far_extractor(self):
        obs = make_obs(own=self.own(extractor_at=(30, 69),
                                    turret_at=(30, 24)))  # extractor 39 out
        map_data = land_map(110, resources=[(30, 69)])

        plan = plan_actions(obs, map_data, econ=3, army=0)

        builds = [c for c in plan if c["kind"] == "build"]
        self.assertEqual(len(builds), 1, plan)
        self.assertEqual(builds[0]["building"], "turretT1")
        self.assertGreater(builds[0]["y"], 55, plan)

    def test_the_choke_builder_gets_an_escort(self):
        obs = make_obs(own=self.own(extractor_at=(30, 69),
                                    turret_at=(30, 24)))
        map_data = land_map(110, resources=[(30, 69)])

        plan = plan_actions(obs, map_data, econ=3, army=0)

        moves = [c for c in plan if c["kind"] == "move"]
        self.assertEqual(len(moves), 1, plan)
        self.assertEqual(len(moves[0]["unit_ids"]), 4, plan)

    def test_the_home_army_holds_at_the_forward_turret(self):
        obs = make_obs(own=self.own(turret_at=(30, 69)))
        map_data = land_map(110, resources=[(30, 69)])

        plan = plan_actions(obs, map_data, econ=0, army=4)

        moves = [c for c in plan if c["kind"] == "move"]
        self.assertEqual(len(moves), 1, plan)
        self.assertEqual((moves[0]["x"], moves[0]["y"]), (30, 69))

    def test_the_home_army_falls_back_to_the_base(self):
        own = list(self.own(turret_at=(31, 25)))
        # The builder is already working, so no new far site is planned and
        # the army has nowhere to escort to.
        own[1] = builder(x=31, y=31,
                         details=(BUILD_EXTRACTOR, BUILD_TURRET),
                         action="build")
        obs = make_obs(own=tuple(own))
        map_data = land_map(110, resources=[(30, 69)])

        plan = plan_actions(obs, map_data, econ=0, army=4)

        moves = [c for c in plan if c["kind"] == "move"]
        self.assertEqual(len(moves), 1, plan)
        self.assertEqual((moves[0]["x"], moves[0]["y"]), (30, 30))


class CreepClearTests(unittest.TestCase):
    """The home army clears an enemy forward building instead of watching."""

    def own(self, tanks, enemy_at):
        own = [command_center(), builder()]
        own += [make_unit(10 + i, "c_tank", 12 + i, 12) for i in range(tanks)]
        enemy = make_unit(90, "landFactory", *enemy_at, domain="build",
                          building=True, footprint=FOOT_FACTORY)
        return make_obs(own=tuple(own), enemies=(enemy,))

    def test_a_forward_factory_is_attacked_by_the_home_army(self):
        obs = self.own(6, (40, 12))  # 30 cells from the centre

        plan = plan_actions(obs, land_map(60), econ=1, army=0)

        moves = [c for c in plan if c["kind"] == "move"]
        self.assertEqual(len(moves), 1)
        self.assertEqual((moves[0]["x"], moves[0]["y"]), (40, 12))
        self.assertEqual(len(moves[0]["unit_ids"]), 6)

    def test_five_units_are_not_enough_to_push_out(self):
        obs = self.own(5, (40, 12))

        plan = plan_actions(obs, land_map(60), econ=1, army=0)

        self.assertFalse(any(c["kind"] == "move" for c in plan), plan)

    def test_a_distant_enemy_building_is_ignored(self):
        obs = self.own(10, (75, 12))  # 65 cells away

        plan = plan_actions(obs, land_map(110), econ=1, army=0)

        self.assertFalse(any(c["kind"] == "move" for c in plan), plan)


class TurretChoiceTests(unittest.TestCase):
    """Ground turrets cannot shoot air (canAttackFlyingUnits: false)."""

    def setUp(self):
        self.own = (command_center(),
                    builder(details=(BUILD_TURRET, BUILD_AA_TURRET)))
        self.map = land_map(24)

    def test_air_in_sight_builds_the_anti_air_turret(self):
        enemies = (make_unit(90, "c_helicopter", 30, 30, domain="air"),)
        obs = make_obs(own=self.own, enemies=enemies)

        plan = plan_actions(obs, self.map, 3, 0)

        self.assertEqual([command["kind"] for command in plan], ["build"])
        self.assertEqual(plan[0]["building"], "c_antiAirTurret")
        self.assertEqual(plan[0]["action"], "b_c_antiAirTurret")

    def test_a_pending_aa_turret_stops_a_second_one(self):
        # 1v1zh ordered four AA towers within one second (about 1600
        # credits) because only finished towers were counted.
        enemies = (make_unit(90, "c_helicopter", 30, 30, domain="air"),)
        obs = make_obs(own=self.own, enemies=enemies)

        plan = plan_actions(obs, self.map, 3, 0,
                            pending_buildings=("c_antiAirTurret",))

        self.assertEqual([c for c in plan if c["kind"] == "build"], [])

    def test_no_air_in_sight_builds_the_plain_turret(self):
        obs = make_obs(own=self.own)

        plan = plan_actions(obs, self.map, 3, 0)

        self.assertEqual(plan[0]["building"], "turretT1")

    def test_a_turret_faces_the_enemy_side_of_the_base(self):
        own = (command_center(x=30, y=30),
               builder(x=31, y=31, details=(BUILD_TURRET,)))
        obs = make_obs(own=own)

        plan = plan_actions(obs, land_map(40), econ=3, army=0)

        x, y = plan[0]["x"], plan[0]["y"]
        # The mirrored base is (9, 9), so the turret leaves the centre on that
        # diagonal instead of hugging (30, 30).
        self.assertLess(x, 30)
        self.assertLess(y, 30)
        self.assertLessEqual(abs(30 - x) + abs(30 - y), 14)

    def test_a_far_extractor_gets_its_own_turret_once_the_base_has_one(self):
        own = (command_center(x=30, y=30),
               builder(x=31, y=31, details=(BUILD_TURRET,)),
               make_unit(7, "c_turret_t1", 31, 28, domain="build",
                         building=True, footprint=FOOT_TURRET),
               make_unit(8, "extractorT1", 18, 20, domain="build",
                         building=True, footprint=FOOT_EXTRACTOR))
        obs = make_obs(own=own)

        plan = plan_actions(obs, land_map(40), econ=3, army=0)

        x, y = plan[0]["x"], plan[0]["y"]
        self.assertLessEqual(abs(x - 18) + abs(y - 20), 8, plan)

    def test_without_a_base_turret_the_first_turret_stays_home(self):
        own = (command_center(x=30, y=30),
               builder(x=31, y=31, details=(BUILD_TURRET,)),
               make_unit(8, "extractorT1", 18, 20, domain="build",
                         building=True, footprint=FOOT_EXTRACTOR))
        obs = make_obs(own=own)

        plan = plan_actions(obs, land_map(40), econ=3, army=0)

        x, y = plan[0]["x"], plan[0]["y"]
        self.assertLessEqual(abs(30 - x) + abs(30 - y), 14, plan)

    def test_air_brings_an_aa_turret_even_when_econ_is_not_turret(self):
        # Observed: a helicopter sat over the army for ~100 s while the macro
        # kept choosing econ=1 (extractors), so no AA turret was ever built.
        enemies = (make_unit(90, "c_helicopter", 30, 30, domain="air"),)
        obs = make_obs(own=self.own, enemies=enemies)

        plan = plan_actions(obs, self.map, 1, 0)

        builds = [c for c in plan if c["kind"] == "build"]
        self.assertTrue(any(c["building"] == "c_antiAirTurret" for c in builds),
                        plan)

    def test_an_existing_aa_turret_stops_further_aa_turrets(self):
        aa = make_unit(4, "c_antiAirTurret", 12, 12, domain="build",
                       building=True, footprint=FOOT_TURRET)
        enemies = (make_unit(90, "c_helicopter", 30, 30, domain="air"),)
        obs = make_obs(own=self.own + (aa,), enemies=enemies)

        plan = plan_actions(obs, self.map, 1, 0)

        self.assertFalse(any(c.get("building") == "c_antiAirTurret"
                             for c in plan), plan)


class ConstructionSerialisationTests(unittest.TestCase):
    """A single builder must finish one site before another is placed.

    Observed failure in the real game: every decision placed a fresh site, so
    the lone builder walked between them and seven factories sat at 0% after
    200 s; with no completed factory no unit was ever produced.
    """

    def site(self, unit_id, x, progress, kind="extractorT1", footprint=FOOT_EXTRACTOR):
        return make_unit(unit_id, kind, x, 10, domain="build", building=True,
                         progress=progress, footprint=footprint)

    def test_unfinished_site_keeps_the_builder_instead_of_a_new_build(self):
        obs = make_obs(own=(
            command_center(),
            builder(details=(BUILD_FACTORY, BUILD_EXTRACTOR)),
            self.site(7, 14, 0.25),
        ))

        plan = plan_actions(obs, land_map(24, resources=((20, 10),)), 2, 0)

        self.assertEqual([command["kind"] for command in plan], ["build"])
        self.assertEqual(plan[0]["building"], "extractorT1")
        self.assertEqual((plan[0]["x"], plan[0]["y"]), (14, 10))
        self.assertEqual(plan[0]["builder_ids"], [2])

    def test_most_advanced_site_is_resumed_first(self):
        obs = make_obs(own=(
            command_center(),
            builder(details=(BUILD_FACTORY, BUILD_EXTRACTOR)),
            self.site(7, 14, 0.2),
            self.site(8, 16, 0.6),
        ))

        plan = plan_actions(obs, land_map(24), 6, 0)

        self.assertEqual([(command["x"], command["y"]) for command in plan],
                         [(16, 10)])

    def test_a_busy_builder_does_not_take_a_second_site(self):
        obs = make_obs(own=(
            command_center(),
            builder(2, action="build"),
            self.site(7, 14, 0.4),
        ))

        plan = plan_actions(obs, land_map(24), 2, 0)

        self.assertEqual(plan, [])

    def test_a_repairing_builder_does_not_take_a_second_site(self):
        # The real game reports the construction order as "repair"; it is just
        # as busy as a "build" order and must not be sent elsewhere.
        obs = make_obs(own=(
            command_center(),
            builder(2, action="repair"),
            self.site(7, 14, 0.4),
        ))

        plan = plan_actions(obs, land_map(24), 2, 0)

        self.assertEqual(plan, [])

    def test_a_covered_site_lets_the_second_builder_start_a_new_one(self):
        # Builder 2 is already on the site; builder 3 should not be wasted on
        # it, it starts the next construction in parallel.
        obs = make_obs(own=(
            command_center(),
            builder(2, action="build"),
            builder(3, 12, 12, details=(BUILD_FACTORY,)),
            self.site(7, 14, 0.5),
        ))

        plan = plan_actions(obs, land_map(24, resources=((20, 10),)), 2, 0)

        self.assertEqual([command["kind"] for command in plan], ["build"])
        self.assertEqual(plan[0]["builder_ids"], [3])
        self.assertEqual(plan[0]["building"], "landFactory")

    def test_an_orphaned_site_is_resumed_by_the_idle_builder(self):
        obs = make_obs(own=(
            command_center(),
            builder(3, 12, 12),
            self.site(7, 14, 0.5),
        ))

        plan = plan_actions(obs, land_map(24, resources=((20, 10),)), 2, 0)

        self.assertEqual([command["kind"] for command in plan], ["build"])
        self.assertEqual(plan[0]["builder_ids"], [3])
        self.assertEqual((plan[0]["x"], plan[0]["y"]), (14, 10))
        self.assertEqual(plan[0]["building"], "extractorT1")

    def test_an_idle_second_builder_starts_parallel_work(self):
        obs = make_obs(own=(
            command_center(),
            builder(2, action="build"),
            builder(3, 12, 12),
        ))

        plan = plan_actions(obs, land_map(24, resources=((20, 10),)), 1, 0)

        self.assertEqual([command["kind"] for command in plan], ["build"])
        self.assertEqual(plan[0]["builder_ids"], [3])
        self.assertEqual(plan[0]["building"], "extractorT1")

    def test_unsupported_site_does_not_block_new_construction(self):
        # A site whose building action this builder does not have cannot be
        # resumed; the bot must still be able to start something else.
        obs = make_obs(own=(
            command_center(),
            builder(details=(BUILD_FACTORY,)),
            self.site(7, 14, 0.1, kind="seaFactory", footprint=FOOT_FACTORY),
        ))

        plan = plan_actions(obs, land_map(24), 2, 0)

        self.assertEqual([command["kind"] for command in plan], ["build"])
        self.assertEqual(plan[0]["building"], "landFactory")

    def test_a_second_builder_is_queued_alongside_the_first(self):
        centre = make_unit(1, "commandCenter", 10, 10, domain="build",
                           building=True, footprint=FOOT_CC,
                           details=(TRAIN_BUILDER,))
        obs = make_obs(own=(centre, builder(details=(BUILD_EXTRACTOR,))))

        plan = plan_actions(obs, land_map(24, resources=((20, 10),)), 1, 0)

        self.assertEqual([command["kind"] for command in plan], ["train", "build"])
        self.assertEqual(plan[0]["unit_type"], "builder")
        self.assertEqual(plan[1]["building"], "extractorT1")

    def test_two_builders_do_not_queue_more(self):
        centre = make_unit(1, "commandCenter", 10, 10, domain="build",
                           building=True, footprint=FOOT_CC,
                           details=(TRAIN_BUILDER,))
        obs = make_obs(own=(centre,
                            builder(2, details=(BUILD_EXTRACTOR,)),
                            builder(3, 12, 12, details=(BUILD_EXTRACTOR,))))

        plan = plan_actions(obs, land_map(24, resources=((20, 10),)), 1, 0)

        self.assertEqual([command["kind"] for command in plan], ["build"])
        self.assertEqual(plan[0]["builder_ids"], [2, 3])

    def test_lost_builder_is_replaced_before_anything_else(self):
        centre = make_unit(1, "commandCenter", 10, 10, domain="build",
                           building=True, footprint=FOOT_CC,
                           details=(TRAIN_BUILDER,))
        obs = make_obs(own=(centre,))

        plan = plan_actions(obs, land_map(24), 2, 1)

        self.assertEqual(plan, [{
            "kind": "train",
            "factory": 1,
            "unit_type": "builder",
            "action": "u_builder",
        }])


class EconomyFloorTests(unittest.TestCase):
    """The simulator starts with an extractor; the real game does not."""

    def test_below_the_floor_an_idle_builder_builds_an_extractor(self):
        obs = make_obs(own=(command_center(),
                            builder(details=(BUILD_EXTRACTOR, BUILD_FACTORY))))
        map_data = land_map(24, resources=((12, 10),))

        plan = plan_actions(obs, map_data, 2, 0)

        self.assertEqual([command["kind"] for command in plan], ["build"])
        self.assertEqual(plan[0]["building"], "extractorT1")
        self.assertEqual((plan[0]["x"], plan[0]["y"]), (12, 10))

    def test_the_policy_choice_applies_once_the_floor_is_met(self):
        first = make_unit(5, "extractorT1", 12, 10, building=True,
                          footprint=FOOT_EXTRACTOR)
        second = make_unit(6, "extractorT2", 16, 10, building=True,
                           footprint=FOOT_EXTRACTOR)
        obs = make_obs(own=(command_center(),
                            builder(details=(BUILD_EXTRACTOR, BUILD_FACTORY)),
                            first, second))

        plan = plan_actions(obs, land_map(24), 2, 0)

        self.assertEqual(plan[0]["building"], "landFactory")

    def test_an_unfinished_extractor_already_counts_for_the_floor(self):
        site = make_unit(5, "extractorT1", 12, 10, building=True,
                         progress=0.4, footprint=FOOT_EXTRACTOR)
        second = make_unit(6, "extractorT2", 16, 10, building=True,
                           footprint=FOOT_EXTRACTOR)

        self.assertEqual(_extractor_count((command_center(), site, second)), 2)
        self.assertEqual(_extractor_count((command_center(),)), 0)

    def test_the_floor_also_fills_a_no_op_econ_decision(self):
        obs = make_obs(own=(command_center(),
                            builder(details=(BUILD_EXTRACTOR, BUILD_FACTORY))))
        map_data = land_map(24, resources=((12, 10),))

        plan = plan_actions(obs, map_data, 0, 0)

        self.assertEqual([command["kind"] for command in plan], ["build"])
        self.assertEqual(plan[0]["building"], "extractorT1")

    def test_a_no_op_decision_stays_empty_once_the_floor_is_met(self):
        first = make_unit(5, "extractorT1", 12, 10, building=True,
                          footprint=FOOT_EXTRACTOR)
        second = make_unit(6, "extractorT2", 16, 10, building=True,
                           footprint=FOOT_EXTRACTOR)
        obs = make_obs(own=(command_center(),
                            builder(details=(BUILD_EXTRACTOR, BUILD_FACTORY)),
                            first, second))

        self.assertEqual(plan_actions(obs, land_map(24), 0, 0), [])

    def test_no_free_pool_falls_back_to_the_policy_choice(self):
        obs = make_obs(own=(command_center(),
                            builder(details=(BUILD_EXTRACTOR, BUILD_FACTORY))))

        plan = plan_actions(obs, land_map(24), 2, 0)

        self.assertEqual(plan[0]["building"], "landFactory")


class EdgeCaseTests(unittest.TestCase):
    def test_empty_observation_and_noops(self):
        obs = make_obs()

        self.assertEqual(plan_actions(obs, {}, 0, 0), [])
        self.assertEqual(plan_actions(obs, {}, 1, 0), [])
        self.assertEqual(plan_actions(obs, {}, 4, 0), [])
        self.assertEqual(plan_actions(obs, {}, 0, 3), [])
        self.assertEqual(plan_actions(obs, {}, 0, 4), [])

    def test_invalid_choices_and_maps_do_not_raise(self):
        obs = make_obs(own=(command_center(), builder(details=(BUILD_TURRET,))))

        self.assertEqual(plan_actions(obs, land_map(24), 99, 0), [])
        self.assertEqual(plan_actions(obs, land_map(24), 0, 99), [])
        self.assertEqual(plan_actions(obs, None, 3, 0), [])
        self.assertEqual(plan_actions(obs, {"width": "x", "height": 3,
                                            "rows": []}, 3, 0), [])
        self.assertEqual(plan_actions(obs, {"width": 24, "height": 24,
                                            "rows": ["." * 24] * 23}, 3, 0), [])

    def test_feature_dict_cannot_be_planned(self):
        # ``bridge.bot_runner`` currently passes the featurised dict; it has no
        # unit ids or action ids, so planning must return an empty plan.
        self.assertEqual(plan_actions({"scalars": None, "grid": None}, {}, 1, 3), [])

    def test_command_category_order_is_fixed(self):
        obs = make_obs(
            own=(command_center(), builder(details=(BUILD_FACTORY,)),
                 factory(5, 20, 20), make_unit(3, "c_tank", 12, 12)),
            enemies=(factory(90, 25, 25),),
        )
        map_data = land_map(30)

        self.assertEqual(
            [command["kind"] for command in plan_actions(obs, map_data, 2, 1)],
            ["build", "train"],
        )
        self.assertEqual(
            [command["kind"] for command in plan_actions(obs, map_data, 2, 3)],
            # Attack also keeps the idle factory busy (upstream of the move).
            ["build", "train", "delegate", "move"],
        )

    def test_plan_is_json_serialisable_pure_data(self):
        obs = make_obs(own=(command_center(),
                            builder(details=(BUILD_FACTORY,)),
                            make_unit(3, "c_tank", 12, 12)),
                       enemies=(factory(90, 20, 20),))
        map_data = land_map(30)

        plans = [
            plan_actions(obs, map_data, 2, 0),
            plan_actions(obs, map_data, 0, 1),
            plan_actions(obs, map_data, 0, 3),
        ]
        for plan in plans:
            self.assertIsInstance(plan, list)
            encoded = json.dumps(plan)
            self.assertIsInstance(encoded, str)
            self.assertEqual(json.loads(encoded), plan)


class AirProductionTests(unittest.TestCase):
    """Air factory and the coordinated air+ground train choice."""

    def test_econ_seven_builds_an_air_factory(self):
        obs = make_obs(own=(command_center(),
                            builder(details=(BUILD_FACTORY,
                                             BUILD_AIR_FACTORY))), funds=1300)
        plan = plan_actions(obs, land_map(24), econ=7, army=0)
        builds = [item for item in plan if item["kind"] == "build"]
        self.assertEqual(len(builds), 1)
        self.assertEqual(builds[0]["building"], "airFactory")
        self.assertEqual(builds[0]["action"], "b_airFactory")

    def test_econ_eight_builds_a_mech_factory(self):
        # The built-in AI fields mech factories; econ 8 is its extended slot.
        obs = make_obs(own=(command_center(),
                            builder(details=(BUILD_FACTORY,
                                             BUILD_MECH_FACTORY))))
        plan = plan_actions(obs, land_map(24), econ=8, army=0)
        builds = [item for item in plan if item["kind"] == "build"]
        self.assertEqual(len(builds), 1)
        self.assertEqual(builds[0]["building"], "mechFactory")
        self.assertEqual(builds[0]["action"], "b_mechFactory")

    def test_econ_ten_builds_an_income_fabricator(self):
        # The built-in AI's fabricator is its only credit generator that does
        # not need a resource pool; econ 10 is the extended slot.
        fabricator = detail("b_fabricatorT1", "fabricatorT1", building=True,
                            footprint=FOOT_FACTORY)
        obs = make_obs(own=(command_center(), builder(details=(fabricator,))),
                       funds=2600)
        plan = plan_actions(obs, land_map(30), econ=10, army=0)
        builds = [item for item in plan if item["kind"] == "build"]
        self.assertEqual(len(builds), 1)
        self.assertEqual(builds[0]["building"], "fabricatorT1")
        self.assertEqual(builds[0]["action"], "b_fabricatorT1")

    def test_build_is_skipped_when_the_price_is_not_there(self):
        # Ordered with 600 credits, the site stood empty and was later marked
        # refused (measured on every air factory order in student matches).
        obs = make_obs(own=(command_center(),
                            builder(details=(BUILD_AIR_FACTORY,))), funds=600)
        plan = plan_actions(obs, land_map(24), econ=7, army=0)
        self.assertEqual([c for c in plan if c["kind"] == "build"], [])
        obs = make_obs(own=(command_center(),
                            builder(details=(BUILD_AIR_FACTORY,))), funds=1300)
        plan = plan_actions(obs, land_map(24), econ=7, army=0)
        self.assertEqual(len([c for c in plan if c["kind"] == "build"]), 1)

    def test_reserved_credits_do_not_count_as_spendable(self):
        obs = make_obs(own=(command_center(),
                            builder(details=(BUILD_AIR_FACTORY,))), funds=1500)
        plan = plan_actions(obs, land_map(24), econ=7, army=0,
                            funds_reserve=1000)
        self.assertEqual([c for c in plan if c["kind"] == "build"], [])

    def test_plain_factory_does_not_become_an_air_factory(self):
        obs = make_obs(own=(command_center(),
                            builder(details=(BUILD_AIR_FACTORY,
                                             BUILD_SEA_FACTORY,
                                             BUILD_FACTORY))))
        plan = plan_actions(obs, land_map(24), econ=2, army=0)
        builds = [item for item in plan if item["kind"] == "build"]
        self.assertEqual(builds[0]["building"], "landFactory")

    def test_army_five_trains_air_and_ground_together(self):
        air_factory = make_unit(5, "airFactory", 15, 15, domain="build",
                                building=True, footprint=FOOT_FACTORY,
                                details=(TRAIN_HELICOPTER,))
        obs = make_obs(own=(command_center(),
                            factory(6, 20, 20, details=(TRAIN_TANK,)),
                            air_factory))
        plan = plan_actions(obs, land_map(24), econ=0, army=5)
        trains = [item for item in plan if item["kind"] == "train"]
        self.assertEqual({item["unit_type"] for item in trains},
                         {"c_tank", "c_helicopter"})

    def test_saving_for_the_aa_hull_stops_other_train_orders(self):
        # Live 1v1: air in sight, no AA hull, 375 credits, and the factories
        # kept ordering tanks, so the AA hull was never affordable.
        obs = make_obs(own=(command_center(), builder(),
                            factory(5, 20, 20, details=(TRAIN_TANK, TRAIN_AA))),
                       enemies=(make_unit(90, "c_helicopter", 40, 40,
                                          domain="air"),),
                       funds=300)
        plan = plan_actions(obs, land_map(24), econ=0, army=0, produce=1)
        self.assertEqual([c for c in plan if c["kind"] == "train"], [])

    def test_an_affordable_aa_hull_is_ordered(self):
        obs = make_obs(own=(command_center(), builder(),
                            factory(5, 20, 20, details=(TRAIN_TANK, TRAIN_AA))),
                       enemies=(make_unit(90, "c_helicopter", 40, 40,
                                          domain="air"),),
                       funds=1000)
        plan = plan_actions(obs, land_map(24), econ=0, army=0, produce=1)
        types = [c["unit_type"] for c in plan if c["kind"] == "train"]
        self.assertIn("hoverTank", types)


class EconomyFloorFundingTests(unittest.TestCase):
    def test_saving_for_a_rebuilt_extractor_stops_train_orders(self):
        obs = make_obs(own=(command_center(), builder(2, 11, 11),
                            factory(5, 20, 20, details=(TRAIN_TANK,))),
                       funds=500)
        plan = plan_actions(obs, land_map(24, resources=[(12, 12)]),
                            econ=0, army=0, produce=1)
        self.assertEqual([c for c in plan if c["kind"] == "train"], [])

    def test_without_a_free_pool_the_factory_keeps_producing(self):
        obs = make_obs(own=(command_center(), builder(2, 11, 11),
                            factory(5, 20, 20, details=(TRAIN_TANK,))),
                       funds=500)
        plan = plan_actions(obs, land_map(24), econ=0, army=0, produce=1)
        self.assertTrue([c for c in plan if c["kind"] == "train"])

    def test_saving_for_a_requested_factory_stops_train_orders(self):
        own = (command_center(),
               builder(2, details=(BUILD_FACTORY,)),
               make_unit(3, "extractorT1", 5, 5, domain="build", building=True,
                         footprint=FOOT_EXTRACTOR),
               make_unit(4, "extractorT1", 7, 7, domain="build", building=True,
                         footprint=FOOT_EXTRACTOR),
               factory(5, 20, 20, details=(TRAIN_TANK,)))
        map_data = land_map(24, resources=[(5, 5), (7, 7)])

        poor = plan_actions(make_obs(own=own, funds=600), map_data,
                            econ=2, army=1, produce=1)
        self.assertEqual([c for c in poor if c["kind"] == "train"], [])

        rich = plan_actions(make_obs(own=own, funds=1200), map_data,
                            econ=2, army=1, produce=1)
        self.assertTrue([c for c in rich if c["kind"] == "build"])
        self.assertTrue([c for c in rich if c["kind"] == "train"])

    def test_upgrade_needs_the_credits(self):
        obs = make_obs(own=(
            command_center(),
            make_unit(3, "extractorT1", 5, 5, domain="build", building=True,
                      footprint=FOOT_EXTRACTOR,
                      details=(UPGRADE_EXTRACTOR_T2,)),
        ), funds=1000)
        plan = plan_actions(obs, {}, econ=4, army=0)
        self.assertFalse([item for item in plan if item["kind"] == "upgrade"])


class RepairBayTests(unittest.TestCase):
    """Econ 9 builds a repair bay, which has no ini definition."""

    def builds(self, funds, details=(BUILD_REPAIRBAY,)):
        obs = make_obs(own=(command_center(), builder(details=details)),
                       funds=funds)
        plan = plan_actions(obs, land_map(24), econ=9, army=0)
        return [command for command in plan if command["kind"] == "build"]

    def test_econ_nine_builds_a_repair_bay(self):
        builds = self.builds(1600)

        self.assertEqual(len(builds), 1)
        self.assertEqual(builds[0]["building"], "repairbay")
        self.assertEqual(builds[0]["action"], "b_repairbay")
        self.assertEqual(builds[0]["footprint"],
                         {"w": 3, "h": 3, "ox": -1, "oy": -1})

    def test_an_unknown_footprint_uses_the_default(self):
        unknown = dict(BUILD_REPAIRBAY, footprint="unknown")

        builds = self.builds(1600, details=(unknown,))

        self.assertEqual(len(builds), 1)
        self.assertEqual(builds[0]["footprint"],
                         {"w": 3, "h": 3, "ox": -1, "oy": -1})

    def test_the_repair_bay_price_gate(self):
        self.assertEqual(self.builds(1400), [])
        self.assertEqual(len(self.builds(1600)), 1)

    def test_a_repair_bay_only_builder_does_not_satisfy_other_choices(self):
        # A builder that only offers the repair bay must not be mistaken for a
        # land factory (econ 2) or an air factory (econ 7).
        obs = make_obs(own=(command_center(),
                            builder(details=(BUILD_REPAIRBAY,))), funds=5000)
        for econ in (2, 7):
            with self.subTest(econ=econ):
                plan = plan_actions(obs, land_map(24), econ=econ, army=0)
                self.assertEqual(
                    [c for c in plan if c["kind"] == "build"], [], plan)


class FreeExtractorSiteTests(unittest.TestCase):
    """How many pools could take an extractor right now (macro signal)."""

    def test_counts_free_reachable_pools(self):
        own = (command_center(1, 10, 10), builder(2, 11, 11))
        world = land_map(80, resources=[(12, 20), (30, 10), (70, 70)])
        obs = make_obs(own=own)
        self.assertEqual(free_extractor_sites(obs, world), 2)

    def test_our_own_extractor_does_not_count_its_pool(self):
        own = (command_center(1, 10, 10),
               make_unit(3, "extractorT1", 12, 20, domain="build",
                         building=True, footprint=FOOT_EXTRACTOR))
        world = land_map(80, resources=[(12, 20), (30, 10)])
        obs = make_obs(own=own)
        self.assertEqual(free_extractor_sites(obs, world), 1)

    def test_an_enemy_extractor_does_not_count_its_pool(self):
        own = (command_center(1, 10, 10),)
        enemy = make_unit(90, "extractorT1", 12, 20, domain="build",
                          building=True, footprint=FOOT_EXTRACTOR)
        world = land_map(80, resources=[(12, 20), (30, 10)])
        obs = make_obs(own=own, enemies=(enemy,))
        self.assertEqual(free_extractor_sites(obs, world), 1)

    def test_the_early_window_reaches_the_far_pool(self):
        own = (command_center(1, 10, 10),)
        world = land_map(80, resources=[(10, 65)])  # 55 cells out
        self.assertEqual(free_extractor_sites(make_obs(own=own, game_s=100),
                                              world), 1)
        self.assertEqual(free_extractor_sites(make_obs(own=own, game_s=300),
                                              world), 0)

    def test_a_reserved_pool_is_not_counted(self):
        own = (command_center(1, 10, 10),)
        world = land_map(80, resources=[(12, 20), (30, 10)])
        obs = make_obs(own=own)
        self.assertEqual(free_extractor_sites(obs, world,
                                              pending_cells={(12, 20)}), 1)

    def test_one_home_pool_stretches_the_early_window(self):
        # Lake/Hills shape: the home pool is close, the next one sits just past
        # the 42-cell early radius.  With only one pool inside 42 the window
        # widens to 55 so the second extractor is still an option.
        own = (command_center(1, 10, 10),)
        world = land_map(80, resources=[(12, 20), (10, 65)])  # 22 and 55 cells
        self.assertEqual(free_extractor_sites(make_obs(own=own, game_s=100),
                                              world), 2)

    def test_two_home_pools_keep_the_early_window_at_42(self):
        own = (command_center(1, 10, 10),)
        world = land_map(80, resources=[(12, 20), (30, 10), (10, 65)])
        self.assertEqual(free_extractor_sites(make_obs(own=own, game_s=100),
                                              world), 2)

    def test_no_command_centre_means_unknown(self):
        own = (builder(2, 11, 11),)
        world = land_map(40, resources=[(12, 20)])
        self.assertIsNone(free_extractor_sites(make_obs(own=own), world))


class ExtractorCapTests(unittest.TestCase):
    """The cap must scale with the map's pool count, not a flat 6."""

    def test_a_sparse_map_keeps_the_old_floor(self):
        own = (command_center(1, 10, 10),)
        world = land_map(80, resources=[(12, 20), (30, 10)])
        self.assertEqual(_extractor_cap(make_obs(own=own), world), MAX_EXTRACTORS)

    def test_a_pool_rich_map_raises_the_cap(self):
        own = (command_center(1, 10, 10),)
        pools = [(12 + i, 20 + i) for i in range(9)]
        world = land_map(80, resources=pools)
        self.assertEqual(_extractor_cap(make_obs(own=own), world), 9)

    def test_island_pools_do_not_count(self):
        # A pool on its own one-tile island is unreachable by a walking builder.
        rows = ["." * 40 for _ in range(40)]
        rows[30] = "." * 10 + "~" * 20 + "." * 10
        rows[31] = "." * 10 + "~" + "." * 2 + "~" + "." * 26
        world = make_map(rows, [(15, 31), (12, 20)])
        own = (command_center(1, 10, 10),)
        self.assertEqual(_extractor_cap(make_obs(own=own), world), MAX_EXTRACTORS)

    def test_no_map_falls_back_to_the_floor(self):
        own = (command_center(1, 10, 10),)
        self.assertEqual(_extractor_cap(make_obs(own=own), None),
                         MAX_EXTRACTORS)


def damaged(unit_id, kind, x, y, hp, max_hp=100):
    """A mobile unit below full health (``make_unit`` is always 100/100)."""
    return UnitObservation(
        unit_id=unit_id, type=kind, domain="land", point=GridPoint(x, y),
        hp=hp, max_hp=max_hp, building=False, progress=1.0)


def bubble(kind):
    return unit_stats.reach_cells(unit_stats.attack_range(kind)) + 1.5


class AirAvoidanceTests(unittest.TestCase):
    """Tanks cannot shoot air, so they must not walk into a gunship's reach."""

    def test_only_aircraft_that_can_hit_ground_are_threats(self):
        gunship = make_unit(90, "lightGunship", 44, 40, domain="air")
        interceptor = make_unit(91, "c_interceptor", 60, 40, domain="air")
        threats = _air_all_threats((gunship, interceptor))
        self.assertEqual(len(threats), 1)
        self.assertEqual(threats[0][:2], (44.0, 40.0))

    def test_units_that_can_shoot_air_do_not_dodge(self):
        tank = make_unit(2, "c_tank", 40, 40)
        missile = make_unit(3, "mechMissile", 40, 41)
        threats = _air_all_threats(
            (make_unit(90, "lightGunship", 44, 40, domain="air"),))
        self.assertTrue(_air_threats_for(tank, threats))
        self.assertEqual(_air_threats_for(missile, threats), [])

    def test_a_route_through_the_bubble_is_detoured(self):
        point = _air_avoid_goal(make_unit(2, "c_tank", 30, 40), (60, 40),
                                [(44.0, 40.0, 6.0)])
        self.assertNotEqual(point, (60, 40))
        self.assertGreaterEqual(
            ((point[0] - 44) ** 2 + (point[1] - 40) ** 2) ** 0.5,
            bubble("lightGunship"))

    def test_a_clear_route_is_left_alone(self):
        self.assertEqual(
            _air_avoid_goal(make_unit(2, "c_tank", 10, 10), (12, 10),
                            [(44.0, 40.0, 6.0)]),
            (12, 10))

    def test_a_tank_under_a_gunship_steps_out_of_its_reach(self):
        own = (command_center(1, 10, 10), make_unit(500, "c_tank", 40, 40))
        enemies = (make_unit(90, "lightGunship", 44, 40, domain="air"),)
        plan = plan_actions(make_obs(own=own, enemies=enemies), {},
                            econ=0, army=3)

        moves = [c for c in plan if c["kind"] == "move"
                 and c["unit_ids"] == [500]]
        self.assertEqual(len(moves), 1)
        x, y = moves[0]["x"], moves[0]["y"]
        self.assertGreaterEqual(((x - 44) ** 2 + (y - 40) ** 2) ** 0.5,
                                bubble("lightGunship"))

    def test_an_interceptor_does_not_scare_a_tank(self):
        # c_interceptor is air-only: it cannot hurt the tank, so the movement
        # layer issues no escape order at all.
        own = (command_center(1, 10, 10), make_unit(501, "c_tank", 40, 40))
        enemies = (make_unit(90, "c_interceptor", 44, 40, domain="air"),)
        self.assertEqual(_kite_commands(own, enemies, (44, 40)), [])


class RepairBayRoutingTests(unittest.TestCase):
    """A repair bay heals one unit at a time; route one patient home."""

    def _plan(self, own, enemies=(), match="repair-test", game_s=10, seq=1):
        return plan_actions(
            make_obs(own=tuple(own), enemies=tuple(enemies), match=match,
                     game_s=game_s, seq=seq),
            {}, econ=0, army=4)

    def _bay_moves(self, plan):
        return [c for c in plan if c["kind"] == "move"
                and (c["x"], c["y"]) == (12, 12)]

    def test_a_damaged_unit_is_sent_home_to_heal(self):
        own = (command_center(1, 10, 10),
               make_unit(2, "repairbay", 12, 12, domain="build",
                         building=True),
               damaged(600, "c_tank", 20, 20, 30))
        plan = self._plan(own, match="repair-heal")
        self.assertEqual([c["unit_ids"] for c in self._bay_moves(plan)],
                         [[600]])

    def test_the_bay_takes_one_patient_at_a_time(self):
        own = (command_center(1, 10, 10),
               make_unit(2, "repairbay", 12, 12, domain="build",
                         building=True),
               damaged(610, "c_tank", 20, 20, 30),
               damaged(611, "c_tank", 22, 22, 40))
        plan = self._plan(own, match="repair-one")
        self.assertEqual([c["unit_ids"] for c in self._bay_moves(plan)],
                         [[610]])

    def test_a_unit_under_fire_is_not_pulled_home(self):
        own = (command_center(1, 10, 10),
               make_unit(2, "repairbay", 12, 12, domain="build",
                         building=True),
               damaged(620, "c_tank", 20, 20, 30))
        enemies = (make_unit(700, "c_tank", 24, 20),)
        plan = self._plan(own, enemies, match="repair-fire")
        self.assertEqual(self._bay_moves(plan), [])

    def test_a_far_unit_is_not_pulled_home(self):
        own = (command_center(1, 10, 10),
               make_unit(2, "repairbay", 12, 12, domain="build",
                         building=True),
               damaged(630, "c_tank", 80, 80, 30))
        plan = self._plan(own, match="repair-far")
        self.assertEqual(self._bay_moves(plan), [])

    def test_the_patient_stays_until_healed(self):
        bay = make_unit(2, "repairbay", 12, 12, domain="build", building=True)
        first = (command_center(1, 10, 10), bay,
                 damaged(640, "c_tank", 20, 20, 30),
                 damaged(641, "c_tank", 22, 22, 50))
        self._plan(first, match="repair-sticky")
        # A worse-off newcomer must not bump the unit already walking home.
        second = (command_center(1, 10, 10), bay,
                  damaged(640, "c_tank", 20, 20, 30),
                  damaged(642, "c_tank", 24, 24, 5))
        plan = self._plan(second, match="repair-sticky", game_s=12, seq=2)
        self.assertEqual([c["unit_ids"] for c in self._bay_moves(plan)],
                         [[640]])


if __name__ == "__main__":
    unittest.main()
