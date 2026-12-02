import unittest

import numpy as np

from rl.real_bc import (build_dataset, classify_building, classify_unit,
                        featurize, label_step)

MAP = {"width": 100, "height": 100,
       "resources": [{"x": 20, "y": 20}, {"x": 80, "y": 80}]}


def snap(game_s, own, enemies):
    return {
        "type": "snapshot", "game_s": game_s, "game_ms": game_s * 1000,
        "seq": game_s, "team": {"id": 0, "funds": 1000.0},
        "own": own, "allies": [], "visible_enemies": enemies,
    }


def building(uid, kind, x=10, y=10):
    return {"id": uid, "type": kind, "building": True, "x": x, "y": y,
            "hp": 100.0, "max_hp": 100.0}


def unit(uid, kind, x=10, y=10, order=None, queue=()):
    out = {"id": uid, "type": kind, "building": False, "x": x, "y": y,
           "hp": 100.0, "max_hp": 100.0,
           "production_queue": list(queue)}
    if order:
        out["current_order"] = order
    return out


class TypeTests(unittest.TestCase):
    def test_classify(self):
        self.assertEqual(classify_building("extractorT1"), ("extractor", 1))
        self.assertEqual(classify_building("extractorT3_overclocked"), ("extractor", 3))
        self.assertEqual(classify_building("landFactory"), ("factory", 1))
        self.assertEqual(classify_building("mechFactoryT2"), ("factory", 2))
        self.assertEqual(classify_building("c_turret_t1"), ("turret", 1))
        self.assertEqual(classify_building("c_antiAirTurretT2"), ("turret", 2))
        self.assertEqual(classify_building("commandCenter"), ("commandcenter", 1))
        self.assertEqual(classify_building("fabricatorT1"), ("fabricator", 1))
        self.assertEqual(classify_building("fabricatorT2"), ("fabricator", 2))
        self.assertEqual(classify_building("outpostT2"), ("outpost", 2))
        self.assertEqual(classify_building("seaFactory"), ("seafactory", 1))
        self.assertEqual(classify_building("experimentalLandFactory"),
                         ("experimental", 1))
        self.assertEqual(classify_unit("builder"), "builder")
        self.assertEqual(classify_unit("hoverTank"), "tank")
        self.assertEqual(classify_unit("heavyArtillery"), "artillery")
        self.assertEqual(classify_unit("scout"), "scout")
        self.assertEqual(classify_unit("c_helicopter"), "air")
        self.assertEqual(classify_unit("u_amphibiousJet"), "air")
        self.assertIsNone(classify_unit("mech_gun"))


class FeatureTests(unittest.TestCase):
    def test_shapes_and_no_nan(self):
        s = snap(30, [building(1, "landFactory"), unit(2, "c_tank", 50, 50)],
                 [building(3, "c_turret_t1", 80, 80)])
        obs = featurize(MAP, s, "local")
        self.assertEqual(obs["scalars"].shape, (53,))
        self.assertEqual(obs["grid"].shape, (7, 8, 8))
        self.assertFalse(np.isnan(obs["scalars"]).any())
        self.assertAlmostEqual(float(obs["grid"][0].sum()), 0.1, places=5)

    def test_fabricator_and_command_centre_are_visible(self):
        s = snap(30, [building(1, "fabricatorT2", 40, 40),
                      building(2, "commandCenter", 60, 60)], [])
        obs = featurize(MAP, s, "local")
        self.assertGreater(obs["scalars"][45], 0.0)   # fabricator count
        self.assertGreater(obs["scalars"][46], 0.0)   # command centre count
        self.assertGreater(obs["scalars"][52], 0.0)   # fabricator income

    def test_enemy_side_swaps(self):
        s = snap(30, [unit(2, "c_tank", 50, 50)],
                 [unit(3, "c_tank", 20, 20)])
        local = featurize(MAP, s, "local")
        enemy = featurize(MAP, s, "enemy")
        self.assertAlmostEqual(float(local["grid"][0].sum()), 0.1, places=5)
        self.assertAlmostEqual(float(enemy["grid"][0].sum()), 0.1, places=5)
        self.assertAlmostEqual(float(local["scalars"][18]), 1 / 25, places=5)
        self.assertAlmostEqual(float(enemy["scalars"][18]), 1 / 25, places=5)


class RangeFeatureTests(unittest.TestCase):
    """The real-game extras: weapon reach, air, health, income, distance."""

    def _featurize(self, own, enemies, funds=1000.0, game_s=120.0):
        s = snap(game_s, own, enemies)
        s["team"]["funds"] = funds
        return featurize(MAP, s, "local")

    def test_tank_in_range_of_a_nearby_tank(self):
        own = [building(1, "landFactory"), unit(2, "c_tank", 50, 50)]
        enemies = [unit(3, "c_tank", 54, 50)]
        obs = self._featurize(own, enemies)
        # c_tank reaches 130 world units = 6.5 cells; the enemy is 4 cells out.
        self.assertAlmostEqual(float(obs["scalars"][35]), 1.0)
        self.assertGreater(float(obs["grid"][5].sum()), 0.0)  # enemy reach
        self.assertGreater(float(obs["grid"][6].sum()), 0.0)  # own reach

    def test_artillery_outranges_a_tank(self):
        own = [building(1, "landFactory"), unit(2, "c_tank", 50, 50)]
        enemies = [unit(3, "c_artillery", 60, 50)]
        obs = self._featurize(own, enemies)
        # Our tank (6.5 cells) cannot touch 10 cells; their artillery (14.5)
        # covers us.  That difference is the whole point of the feature.
        self.assertAlmostEqual(float(obs["scalars"][35]), 0.0)
        self.assertAlmostEqual(float(obs["scalars"][36]), 1.0)
        self.assertLess(float(obs["scalars"][44]), 0.0)  # range disadvantage

    def test_income_comes_from_extractor_tiers(self):
        own = [building(1, "extractorT1"), building(2, "extractorT3")]
        obs = self._featurize(own, [])
        self.assertAlmostEqual(float(obs["scalars"][40]), (8.0 + 20.0) / 40.0)

    def test_air_and_aa_counts(self):
        own = [unit(2, "mechMissile", 40, 40)]  # mobile, can attack flying
        enemies = [unit(3, "c_helicopter", 45, 45)]
        obs = self._featurize(own, enemies)
        self.assertAlmostEqual(float(obs["scalars"][27]), 1 / 6.0)  # enemy air
        self.assertAlmostEqual(float(obs["scalars"][28]), 1 / 6.0)  # our AA


class LabelTests(unittest.TestCase):
    def test_new_building_is_econ(self):
        prev = snap(10, [building(1, "landFactory")], [])
        cur = snap(12, [building(1, "landFactory"), building(2, "extractorT1", 30, 30)], [])
        self.assertEqual(label_step(prev, cur), (1, 0))

    def test_upgrade_is_upgrade_action(self):
        prev = snap(10, [building(1, "extractorT1")], [])
        cur = snap(12, [building(1, "extractorT2")], [])
        self.assertEqual(label_step(prev, cur), (4, 0))

    def test_production_is_army(self):
        prev = snap(10, [building(1, "landFactory")], [])
        cur = snap(12, [building(1, "landFactory")],
                   [])
        cur["own"][0]["production_queue"] = [
            {"action": "u_c_tank", "unit_type": "c_tank", "count": 1}]
        self.assertEqual(label_step(prev, cur), (0, 1))

    def test_attack_move(self):
        prev = snap(10, [unit(1, "c_tank", 10, 10)], [building(9, "commandCenter", 90, 90)])
        cur = snap(12, [unit(1, "c_tank", 20, 20,
                             order={"kind": "attack_move", "x": 90, "y": 90})],
                   [building(9, "commandCenter", 90, 90)])
        self.assertEqual(label_step(prev, cur)[1], 3)

    def test_dataset_pairs_windows(self):
        snaps = [snap(10, [building(1, "landFactory")], []),
                 snap(12, [building(1, "landFactory"), building(2, "extractorT1")], []),
                 snap(25, [building(1, "landFactory")], [])]
        data = build_dataset([{"map": MAP, "snaps": snaps}], "local")
        self.assertIsNotNone(data)
        self.assertEqual(len(data["econ"]), 1)
        self.assertEqual(int(data["econ"][0]), 1)

    def test_fast_snapshots_pair_at_the_label_horizon(self):
        """A 200 ms snapshot stream must still produce training pairs."""
        factory = building(1, "landFactory")
        snaps = [snap(10.0, [factory], []),
                 snap(10.2, [factory], []),
                 snap(10.4, [factory], []),
                 snap(11.0, [factory, building(2, "extractorT1")], []),
                 snap(11.4, [factory, building(2, "extractorT1")], [])]
        data = build_dataset([{"map": MAP, "snaps": snaps}], "local")
        self.assertIsNotNone(data)
        self.assertEqual(len(data["econ"]), 3)
        self.assertIn(1, data["econ"].tolist())


class SessionLoadTests(unittest.TestCase):
    def test_a_stale_previous_match_snapshot_is_dropped(self):
        import json
        import os
        import tempfile

        from rl.real_bc import load_sessions

        def row(kind, match_id, game_s):
            return json.dumps({"type": "snapshot", "match_id": match_id,
                               "game_s": game_s, "game_ms": game_s * 1000,
                               "seq": game_s, "own": [], "allies": [],
                               "visible_enemies": []})

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "session.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"type": "map", "width": 20,
                                         "height": 20, "rows": [],
                                         "resources": []}) + "\n")
                handle.write(row("snapshot", "old", 506) + "\n")
                for game_s in (10, 20, 30):
                    handle.write(row("snapshot", "new", game_s) + "\n")
            sessions = load_sessions([path])

        self.assertEqual(len(sessions), 1)
        self.assertEqual([s["game_s"] for s in sessions[0]["snaps"]],
                         [10, 20, 30])

    def test_each_match_in_one_file_becomes_its_own_session(self):
        import json
        import os
        import tempfile

        from rl.real_bc import load_sessions

        def row(match_id, game_s):
            return json.dumps({"type": "snapshot", "match_id": match_id,
                               "game_s": game_s, "game_ms": game_s * 1000,
                               "seq": game_s, "own": [], "allies": [],
                               "visible_enemies": []})

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "session.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"type": "map", "width": 20,
                                         "height": 20, "rows": [],
                                         "resources": []}) + chr(10))
                for game_s in (10, 20, 30):
                    handle.write(row("m1", game_s) + chr(10))
                for game_s in (10, 20):
                    handle.write(row("m2", game_s) + chr(10))
            sessions = load_sessions([path])

        self.assertEqual([s["match_id"] for s in sessions], ["m1", "m2"])
        self.assertEqual([len(s["snaps"]) for s in sessions], [3, 2])


class BenchmarkTests(unittest.TestCase):
    """``benchmark`` must accept the teacher-sized net, not the 24/5 default."""

    def test_teacher_sized_net_is_benchmarked(self):
        from rl.ppo import ActorCritic
        from rl.real_bc import SCALARS, GRID_PLANES, benchmark

        net = ActorCritic(n_scalars=SCALARS, in_channels=GRID_PLANES)
        perf = benchmark(net, runs=5)
        self.assertGreater(perf["mean_ms"], 0.0)
        self.assertEqual(perf["params"],
                         sum(p.numel() for p in net.parameters()))

    def test_simulator_sized_net_still_works(self):
        from rl.ppo import ActorCritic
        from rl.real_bc import benchmark

        perf = benchmark(ActorCritic(), runs=5)
        self.assertGreater(perf["mean_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()


class SessionSlimmingTests(unittest.TestCase):
    """A 1 GB recording must not be kept as action tables in memory."""

    def test_snapshots_keep_only_training_fields(self):
        import json
        import os
        import tempfile

        from rl.real_bc import load_sessions

        unit = {"id": 1, "type": "c_tank", "x": 1, "y": 2, "hp": 5,
                "max_hp": 5, "building": False, "domain": "land",
                "movement": "LAND", "production_queue": [{"unit": "x"}],
                "current_order": None, "actions": ["a"] * 50,
                "action_details": [{"x": 1}] * 50, "footprint": {"w": 1}}

        def row(game_s):
            return json.dumps({"type": "snapshot", "match_id": "m",
                               "game_s": game_s, "game_ms": game_s * 1000,
                               "seq": game_s,
                               "team": {"id": 0, "funds": 100, "extra": 1},
                               "own": [unit], "allies": [],
                               "visible_enemies": []})

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "session.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"type": "map", "width": 20,
                                         "height": 20, "rows": [],
                                         "resources": []}) + "\n")
                handle.write(row(1) + "\n")
                handle.write(row(2) + "\n")
            sessions = load_sessions([path])

        snap = sessions[0]["snaps"][0]
        self.assertEqual(snap["team"], {"id": 0, "funds": 100})
        kept = snap["own"][0]
        self.assertNotIn("actions", kept)
        self.assertNotIn("action_details", kept)
        self.assertNotIn("footprint", kept)
        self.assertEqual(kept["production_queue"], [{"unit": "x"}])
        self.assertEqual(kept["movement"], "LAND")
