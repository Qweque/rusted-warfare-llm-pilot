import json
import os
import tempfile
import unittest

import torch

from rl.ai_dump import (build_dataset, expand_paths, intent_econ,
                        load_compatible, load_dumps, load_intents,
                        opponent_units, synth_snapshots)

MAP = {"width": 110, "height": 110, "resources": [{"x": 83, "y": 77}]}


def dump(game_s, units, funds=2000.0):
    return {"game_s": game_s, "team": 1, "funds": funds, "units": units}


def building(uid, kind, x, y, queue=None):
    row = {"id": uid, "type": kind, "building": True, "x": x, "y": y}
    if queue is not None:
        row["production_queue"] = queue
    return row


def mobile(uid, kind, x, y, order=None):
    row = {"id": uid, "type": kind, "building": False, "x": x, "y": y}
    if order is not None:
        row["current_order"] = order
    return row


class AiDumpDatasetTests(unittest.TestCase):
    def setUp(self):
        self.session = {
            "map": MAP,
            "snaps": [
                {"game_s": 5, "own": [mobile(1, "c_tank", 80, 80)]},
                {"game_s": 10, "own": [mobile(1, "c_tank", 79, 80)]},
                {"game_s": 15, "own": [mobile(1, "c_tank", 78, 80)]},
            ],
        }
        self.dumps = [
            dump(5, [building(10, "commandCenter", 23, 18),
                     mobile(11, "builder", 23, 19)]),
            dump(10, [building(10, "commandCenter", 23, 18),
                      building(12, "extractorT1", 32, 27),
                      building(13, "landFactory", 30, 25,
                               queue=[{"action": "u_c_tank",
                                       "unit_type": "c_tank"}]),
                      mobile(11, "builder", 24, 20)]),
            dump(15, [building(10, "commandCenter", 23, 18),
                      building(12, "extractorT2", 32, 27),
                      building(13, "landFactory", 30, 25),
                      mobile(14, "c_tank", 40, 40,
                             order={"kind": "attack_move", "x": 80, "y": 80})]),
        ]

    def test_load_dumps_sorts_and_ignores_other_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ai-dump.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(self.dumps[2]) + "\n")
                handle.write('{"type": "snapshot"}\n')
                handle.write(json.dumps(self.dumps[0]) + "\n")
            rows = load_dumps(path)
            self.assertEqual([r["game_s"] for r in rows], [5, 15])

    def test_load_dumps_unwraps_the_java_map_shape(self):
        # llm1/llm2/student1 recorded ``units`` as the admin verb's map:
        # {"units": [...], "funds": <credits>}.  The loader treated those rows
        # as "no unit list" and dropped 274 of 354 dumps.
        wrapped = {"game_s": 7, "team": 1,
                   "units": {"units": [building(10, "commandCenter", 23, 18)],
                             "funds": 1234.5}}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ai-dump.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(wrapped) + "\n")
            rows = load_dumps(path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["funds"], 1234.5)
            self.assertEqual(len(rows[0]["units"]), 1)
            self.assertEqual(rows[0]["units"][0]["type"], "commandCenter")

    def test_synth_snapshot_uses_dump_units_and_funds(self):
        snaps = synth_snapshots(self.dumps, self.session)
        self.assertEqual(snaps[0]["team"]["funds"], 2000.0)
        self.assertEqual(len(snaps[0]["own"]), 2)

    def test_local_team_sees_its_own_fog_not_the_dump_as_enemy(self):
        # Teacher mode: the built-in AI played our slot.  Our team's dumps must
        # be paired with the recording's visible_enemies; using ``own`` there
        # would make the dumped team fight itself.
        from rl.ai_dump import local_team, synth_snapshots

        session = {
            "map": MAP,
            "snaps": [{"game_s": 10,
                       "own": [mobile(1, "c_tank", 80, 80)],
                       "visible_enemies": [mobile(9, "c_tank", 40, 40)]}],
        }
        rows = {0: [{"game_s": 10, "units": [mobile(1, "c_tank", 80, 80)]}],
                1: [{"game_s": 10, "units": [mobile(9, "c_tank", 40, 40)]}]}
        self.assertEqual(local_team(rows, session), 0)
        snaps = synth_snapshots(rows[0], session, team=0, local=0)
        self.assertEqual([u["id"] for u in snaps[0]["visible_enemies"]], [9])
        snaps = synth_snapshots(rows[1], session, team=1, local=0)
        self.assertEqual([u["id"] for u in snaps[0]["visible_enemies"]], [1])

    def test_opponent_units_come_from_the_nearest_recording(self):
        self.assertEqual(opponent_units(self.session, 11)[0]["id"], 1)
        self.assertEqual(opponent_units(self.session, 100), [])

    def test_dataset_labels_new_building_upgrade_and_queue(self):
        data = build_dataset(self.dumps, self.session)
        self.assertIsNotNone(data)
        # Pair (5 -> 20): new extractor wins over the simultaneous factory.
        self.assertEqual(int(data["econ"][0]), 1)
        # A new c_tank queue item labels tank production.
        self.assertEqual(int(data["army"][0]), 1)
        # Pair (20 -> 30): extractor tier upgrade.
        self.assertEqual(int(data["econ"][1]), 4)
        # The order at 30 s is not labelled until a later dump exists.
        self.assertEqual(len(data["econ"]), 2)

    def test_air_and_mech_factories_get_their_own_actions(self):
        # The built-in AI's deciding build (airFactory at ~30 s, mechFactory
        # later) used to be labelled "factory" by classify_building, so the
        # student could never learn the action.
        from rl.ai_dump import label_ai

        prev = {"own": [building(10, "commandCenter", 23, 18)]}
        air = {"own": [building(10, "commandCenter", 23, 18),
                       building(20, "airFactory", 30, 25)]}
        mech = {"own": [building(10, "commandCenter", 23, 18),
                        building(21, "mechFactory", 32, 27)]}
        self.assertEqual(label_ai(prev, air)[0], 7)
        self.assertEqual(label_ai(prev, mech)[0], 8)

    def test_repair_bays_get_their_own_econ_action(self):
        from rl.ai_dump import _building_class, label_ai

        self.assertEqual(_building_class("repairBay"), "repairbay")
        prev = {"own": [building(10, "commandCenter", 23, 18)]}
        repair = {"own": [building(10, "commandCenter", 23, 18),
                          building(23, "repairBay", 34, 29)]}
        self.assertEqual(label_ai(prev, repair)[0], 9)

    def test_air_production_and_attack_orders_are_labelled(self):
        from rl.ai_dump import label_ai

        prev = {"own": [building(10, "commandCenter", 23, 18)]}
        air = {"own": [building(10, "commandCenter", 23, 18),
                       building(22, "airFactory", 30, 25,
                                queue=[{"action": "u_helicopter",
                                        "unit_type": "helicopter"}]),
                       mobile(30, "builder", 24, 20)]}
        self.assertEqual(label_ai(prev, air)[1], 5)
        # A unit ordered away from home (no enemy in sight) is an attack.
        push = {"own": [building(10, "commandCenter", 23, 18),
                        mobile(31, "c_tank", 60, 60,
                               order={"kind": "move", "x": 90, "y": 90})]}
        self.assertEqual(label_ai(prev, push)[1], 3)

    def test_production_is_labelled_separately_from_the_stance(self):
        """An attacking AI with a full queue still teaches production."""
        from rl.ai_dump import label_ai

        prev = {"own": [building(10, "commandCenter", 23, 18)]}
        attacking = {"own": [
            building(10, "commandCenter", 23, 18),
            building(20, "landFactory", 30, 25,
                     queue=[{"action": "u_c_tank", "unit_type": "c_tank"}]),
            mobile(31, "c_tank", 60, 60, order={"kind": "move", "x": 90, "y": 90}),
        ]}
        econ, army, produce = label_ai(prev, attacking)
        self.assertEqual(army, 3)
        self.assertEqual(produce, 1)

    def test_queue_priority_prefers_air_then_artillery(self):
        from rl.ai_dump import _queued_kind

        own = [building(20, "landFactory", 30, 25,
                        queue=[{"unit_type": "c_tank"}]),
               building(22, "airFactory", 32, 27,
                        queue=[{"unit_type": "helicopter"}]),
               building(23, "landFactory", 34, 29,
                        queue=[{"unit_type": "c_artillery"}])]
        self.assertEqual(_queued_kind(own), 5)  # air
        self.assertEqual(_queued_kind(own[:1]), 1)  # tank
        self.assertEqual(_queued_kind([]), 0)

    def test_dataset_carries_the_production_labels(self):
        data = build_dataset(self.dumps, self.session)
        self.assertEqual(data["produce"].tolist(), [1, 0])

    def test_augmented_states_reuse_the_same_label(self):
        # Each pair keeps its label; extra copies only weaken the own state so
        # the net sees the "few buildings" states a behind student lives in.
        plain = build_dataset(self.dumps, self.session)
        more = build_dataset(self.dumps, self.session, augment=2, seed=0)
        self.assertEqual(len(more["econ"]), 3 * len(plain["econ"]))
        self.assertEqual(int(more["econ"][0]), int(plain["econ"][0]))
        self.assertEqual(int(more["econ"][1]), int(plain["econ"][0]))
        # A state without its command centre would be illegal; it is kept.
        self.assertTrue(more["grid"][1][2].sum() > 0)

    def test_persist_keeps_the_last_build_label(self):
        # A build takes ~10 s; without persistence every completed-building
        # window is "0" and the policy learns to idle.  The 15 s window has
        # no event but is still building the 10 s upgrade.
        rows = self.dumps + [dump(20, self.dumps[2]["units"])]
        plain = build_dataset(rows, self.session)
        kept = build_dataset(rows, self.session, persist_s=12.0)
        self.assertEqual(len(kept["econ"]), len(plain["econ"]))
        self.assertEqual(int(plain["econ"][0]), 1)
        self.assertEqual(int(kept["econ"][2]), 4)  # inherited from the upgrade

    def test_holdout_split_sizes(self):
        import numpy as np
        from rl.ai_dump import split_holdout

        data = {
            "scalars": np.zeros((10, 24), dtype=np.float32),
            "grid": np.zeros((10, 5, 8, 8), dtype=np.float32),
            "econ": np.arange(10), "army": np.arange(10),
        }
        train, val = split_holdout(data, val_frac=0.2, seed=0)
        self.assertEqual(len(train["econ"]), 8)
        self.assertEqual(len(val["econ"]), 2)

    def test_grouped_holdout_keeps_a_match_on_one_side(self):
        # Random windows from one match leak neighbouring seconds into both
        # sets; a grouped split answers across-match generalisation instead.
        import numpy as np
        from rl.ai_dump import split_holdout

        groups = np.array(["m1"] * 4 + ["m2"] * 4 + ["m3"] * 4, dtype=object)
        data = {
            "scalars": np.zeros((12, 24), dtype=np.float32),
            "grid": np.zeros((12, 5, 8, 8), dtype=np.float32),
            "econ": np.arange(12), "army": np.arange(12),
            "groups": groups,
        }
        train, val = split_holdout(data, val_frac=0.25, seed=0, by_group=True)
        self.assertGreater(len(val["econ"]), 0)
        self.assertGreater(len(train["econ"]), 0)
        self.assertEqual(len(val["econ"]) % 4, 0)
        self.assertEqual(len(train["econ"]) + len(val["econ"]), 12)

    def test_the_split_keeps_every_head_target(self):
        # ``produce`` was dropped by the split for one training run, so the
        # production head stayed untrained while the other two learned.
        import numpy as np
        from rl.ai_dump import split_holdout

        data = {
            "scalars": np.zeros((10, 45), dtype=np.float32),
            "grid": np.zeros((10, 7, 8, 8), dtype=np.float32),
            "econ": np.arange(10), "army": np.arange(10),
            "produce": np.arange(10),
            "groups": np.array(["m1"] * 5 + ["m2"] * 5, dtype=object),
        }
        train, val = split_holdout(data, val_frac=0.2, seed=0, by_group=True)
        self.assertIn("produce", train)
        self.assertIn("produce", val)
        self.assertEqual(len(train["produce"]), len(train["econ"]))
        self.assertEqual(len(val["produce"]), len(val["econ"]))

    def test_grouped_holdout_falls_back_to_a_random_split(self):
        import numpy as np
        from rl.ai_dump import split_holdout

        data = {
            "scalars": np.zeros((10, 24), dtype=np.float32),
            "grid": np.zeros((10, 5, 8, 8), dtype=np.float32),
            "econ": np.arange(10), "army": np.arange(10),
            "groups": np.array(["m1"] * 10, dtype=object),
        }
        train, val = split_holdout(data, val_frac=0.2, seed=0, by_group=True)
        self.assertEqual(len(val["econ"]), 2)

    def test_recording_dataset_labels_the_teacher_stream(self):
        # In teacher mode the recorded local player is the built-in AI, so the
        # 2 Hz recording is a denser copy of the same demonstration.
        from rl.ai_dump import build_recording_dataset

        base = [building(10, "commandCenter", 89, 85),
                mobile(11, "builder", 88, 86)]
        with_ext = base + [building(12, "extractorT1", 83, 77)]
        snaps = [{"game_s": t, "own": base}
                 for t in (0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)]
        snaps += [{"game_s": t, "own": with_ext}
                  for t in (4.5, 5.0, 5.5, 6.0, 6.5, 7.0)]
        data = build_recording_dataset({"map": MAP, "snaps": snaps,
                                        "match_id": "m1"})
        self.assertIsNotNone(data)
        self.assertIn(1, data["econ"].tolist())
        self.assertEqual(set(data["groups"].tolist()), {"m1"})

    def test_recording_dataset_needs_a_map(self):
        from rl.ai_dump import build_recording_dataset

        self.assertIsNone(build_recording_dataset({"snaps": []}))

    def test_no_session_means_no_map_and_no_dataset(self):
        self.assertIsNone(build_dataset(self.dumps, None))

    def test_each_match_is_paired_with_its_own_recording(self):
        """One dump file can hold several matches; fog must not cross them."""
        from rl.ai_dump import build_all

        def dump_row(match_id, game_s, funds):
            return {"game_s": game_s, "team": 0, "funds": funds,
                    "match_id": match_id,
                    "units": [building(10, "commandCenter", 89, 85),
                              mobile(11, "builder", 88, 86)]}

        def snap(match_id, game_s, enemies):
            return {"type": "snapshot", "game_s": game_s, "match_id": match_id,
                    "team": {"id": 0, "funds": 2000.0},
                    "own": [building(10, "commandCenter", 89, 85),
                            mobile(11, "builder", 88, 86)],
                    "visible_enemies": enemies}

        three_tanks = [mobile(100 + i, "c_tank", 80, 80) for i in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = os.path.join(tmp, "run-x")
            os.makedirs(run_dir)
            dump_path = os.path.join(run_dir, "ai-dump.jsonl")
            with open(dump_path, "w", encoding="utf-8") as handle:
                for match_id in ("mA", "mB"):
                    for game_s in (5, 10, 15):
                        handle.write(json.dumps(
                            dump_row(match_id, game_s, 2000.0)) + "\n")
            session_path = os.path.join(run_dir, "session-1.jsonl")
            with open(session_path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"type": "map", "width": 110,
                                         "height": 110,
                                         "resources": []}) + "\n")
                for match_id, enemies in (("mA", three_tanks), ("mB", [])):
                    for game_s in (5, 10, 15):
                        handle.write(json.dumps(
                            snap(match_id, game_s, enemies)) + "\n")
            data, used = build_all([dump_path], [session_path], teams={0})

        self.assertIsNotNone(data)
        self.assertEqual(used, 2)
        groups = data["groups"].tolist()
        self.assertEqual(set(groups), {"run-x:mA", "run-x:mB"})
        enemy_tanks = data["scalars"][:, 20]  # index 20 = visible enemy tanks
        for sample_group, value in zip(groups, enemy_tanks):
            if sample_group.endswith(":mA"):
                self.assertAlmostEqual(float(value), 3 / 25.0, places=6)
            else:
                self.assertEqual(float(value), 0.0)


if __name__ == "__main__":
    unittest.main()


class CheckpointLoadTests(unittest.TestCase):
    """A good old checkpoint must seed a wider net instead of being discarded."""

    def test_narrow_econ_head_loads_into_a_wide_net(self):
        from rl.ppo import ActorCritic

        narrow = ActorCritic(econ_classes=9)
        wide = ActorCritic(econ_classes=10)
        state = narrow.state_dict()
        old, new = load_compatible(wide, state)
        self.assertEqual((old, new), (9, 10))
        self.assertTrue(torch.equal(wide.econ.weight[:9], state["econ.weight"]))
        self.assertTrue(torch.isfinite(wide.econ.weight[9]).all())
        self.assertTrue(torch.equal(wide.econ.bias[:9], state["econ.bias"]))
        self.assertTrue(torch.isfinite(wide.econ.bias[9]).all())
        for key, value in state.items():
            if key.startswith("econ."):
                continue
            self.assertTrue(torch.equal(wide.state_dict()[key], value), key)

    def test_r6_shape_loads_into_the_extended_action_space(self):
        from rl.ppo import ActorCritic

        narrow = ActorCritic(n_scalars=45, in_channels=7, econ_classes=10,
                             produce_classes=7)
        wide = ActorCritic(n_scalars=53, in_channels=7, econ_classes=17,
                           produce_classes=12)
        state = narrow.state_dict()
        old, new = load_compatible(wide, state)
        self.assertEqual((old, new), (10, 17))
        merged = wide.state_dict()
        self.assertTrue(torch.equal(merged["econ.weight"][:10],
                                    state["econ.weight"]))
        self.assertTrue(torch.equal(merged["produce.weight"][:7],
                                    state["produce.weight"]))
        self.assertTrue(torch.equal(merged["scalar_fc.0.weight"][:, :45],
                                    state["scalar_fc.0.weight"]))
        self.assertTrue((merged["scalar_fc.0.weight"][:, 45:] == 0).all())
        self.assertTrue(torch.equal(merged["econ.bias"][17 - 7:],
                                    torch.full((7,), -8.0)))
        self.assertTrue(torch.isfinite(merged["econ.weight"][10:]).all())
        self.assertTrue(torch.equal(merged["value.weight"],
                                    state["value.weight"]))

    def test_other_shape_mismatch_is_rejected(self):
        from rl.ppo import ActorCritic

        with self.assertRaisesRegex(SystemExit, "conv\\.0\\.weight"):
            load_compatible(ActorCritic(in_channels=7),
                            ActorCritic(in_channels=5).state_dict())

    def test_comma_separated_globs_are_merged_and_deduped(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name in ("run-a", "run-b"):
                run_dir = os.path.join(tmp, name)
                os.makedirs(run_dir)
                path = os.path.join(run_dir, "ai-dump.jsonl")
                with open(path, "w", encoding="utf-8"):
                    pass
                paths.append(path)
            spec = (f"{paths[0]},{paths[1]},"
                    f"{os.path.join(tmp, '*', 'ai-dump.jsonl')}")
            self.assertEqual(expand_paths(spec), sorted(set(paths)))


class ClassWeightTests(unittest.TestCase):
    """Full inverse-frequency weighting makes rare labels win everywhere."""

    def test_power_zero_is_uniform(self):
        import numpy as np
        from rl.real_bc import _class_weights

        labels = np.array([0] * 90 + [7] * 10, dtype=np.int64)
        weights = _class_weights(labels, 9, power=0.0)
        self.assertAlmostEqual(weights[0], weights[7], places=6)

    def test_full_power_boosts_the_rare_label(self):
        import numpy as np
        from rl.real_bc import _class_weights

        labels = np.array([0] * 90 + [7] * 10, dtype=np.int64)
        weights = _class_weights(labels, 9)
        self.assertGreater(weights[7], weights[0])


class DecisionMetricsTests(unittest.TestCase):
    """Validation metrics must report every head and the build rate, not the
    no-op share that overall accuracy is dominated by."""

    def setUp(self):
        import numpy as np
        from rl.ppo import ActorCritic

        torch.manual_seed(0)
        self.net = ActorCritic(n_scalars=4, in_channels=1, econ_classes=3,
                               produce_classes=3)
        n = 16
        self.data = {
            "scalars": np.random.default_rng(0).normal(size=(n, 4)
                                                  ).astype(np.float32),
            "grid": np.random.default_rng(1).random((n, 1, 8, 8)
                                                    ).astype(np.float32),
            "econ": np.array([0, 1, 2, 0] * 4, dtype=np.int64),
            "army": np.array([0, 1, 3, 0] * 4, dtype=np.int64),
            "produce": np.array([0, 1, 0, 2] * 4, dtype=np.int64),
        }

    def test_decision_metrics_covers_every_head(self):
        from rl.real_bc import decision_metrics

        metrics = decision_metrics(self.net, self.data)
        keys = ("n", "econ_acc", "army_acc", "econ_rate_label",
                "econ_rate_pred", "joint", "produce_acc", "econ_macro_f1")
        for key in keys:
            self.assertIn(key, metrics)
        self.assertEqual(metrics["n"], 16)
        for key in keys[1:]:
            self.assertGreaterEqual(metrics[key], 0.0)
            self.assertLessEqual(metrics[key], 1.0)
        expected = float((self.data["econ"] != 0).mean())
        self.assertAlmostEqual(metrics["econ_rate_label"], expected, places=6)
        self.assertGreaterEqual(metrics["econ_rate_pred"], 0.0)
        self.assertLessEqual(metrics["econ_rate_pred"], 1.0)

    def test_decision_metrics_omits_produce_without_the_head(self):
        from rl.ppo import ActorCritic
        from rl.real_bc import decision_metrics

        net = ActorCritic(n_scalars=4, in_channels=1, econ_classes=3)
        metrics = decision_metrics(net, self.data)
        self.assertNotIn("produce_acc", metrics)

    def test_econ_macro_f1_gives_every_used_class_equal_weight(self):
        from rl.real_bc import decision_metrics

        class _Head:
            out_features = 3

        class AlwaysNone:
            produce = None
            econ = _Head()

            def eval(self):
                return self

            def train(self):
                return self

            def __call__(self, scalars, grids):
                logits = torch.zeros(scalars.shape[0], 3)
                logits[:, 0] = 10.0
                return (logits, torch.zeros(scalars.shape[0], 4))

        metrics = decision_metrics(AlwaysNone(), self.data)
        # Class 0: tp=8 fp=8 -> 16/24; classes 1 and 2 are never predicted.
        self.assertAlmostEqual(metrics["econ_macro_f1"],
                               (16.0 / 24.0 + 0.0 + 0.0) / 3.0, places=5)

    def test_train_stage_early_stops_when_joint_stops_improving(self):
        from unittest import mock

        import numpy as np
        from rl.ppo import ActorCritic
        from rl.real_bc import train_stage

        net = ActorCritic(n_scalars=4, in_channels=1, econ_classes=3)
        n = 16
        data = {
            "scalars": np.zeros((n, 4), dtype=np.float32),
            "grid": np.zeros((n, 1, 8, 8), dtype=np.float32),
            "econ": np.zeros(n, dtype=np.int64),
            "army": np.zeros(n, dtype=np.int64),
        }
        values = [0.9, 0.8, 0.7, 0.6, 0.5]
        calls = {"i": 0}

        def fake_metrics(net, data, device="cpu"):
            value = values[min(calls["i"], len(values) - 1)]
            calls["i"] += 1
            return {"joint": value, "econ_rate_pred": 0.0,
                    "econ_rate_label": 0.0}

        with mock.patch("rl.real_bc.decision_metrics",
                        side_effect=fake_metrics):
            result = train_stage(net, data, epochs=20, batch=8, val=data,
                                 eval_every=1, patience=2)
        self.assertEqual(result["epochs_run"], 3)
        self.assertEqual(result["best_epoch"], 1)

    def test_train_stage_without_validation_runs_every_epoch(self):
        import numpy as np
        from rl.ppo import ActorCritic
        from rl.real_bc import train_stage

        net = ActorCritic(n_scalars=4, in_channels=1, econ_classes=3)
        n = 8
        data = {
            "scalars": np.zeros((n, 4), dtype=np.float32),
            "grid": np.zeros((n, 1, 8, 8), dtype=np.float32),
            "econ": np.zeros(n, dtype=np.int64),
            "army": np.zeros(n, dtype=np.int64),
        }
        result = train_stage(net, data, epochs=4, batch=4)
        self.assertEqual(result["epochs_run"], 4)
        self.assertIsNone(result["best_epoch"])
        self.assertIsNone(result["best_score"])


class BaselineKeptTests(unittest.TestCase):
    """Fine-tuning must not end below the checkpoint it started from."""

    def test_a_worse_run_keeps_the_initial_weights(self):
        from unittest import mock

        import numpy as np
        from rl.ppo import ActorCritic
        from rl.real_bc import train_stage

        torch.manual_seed(0)
        net = ActorCritic(n_scalars=4, in_channels=1, econ_classes=3)
        before = {key: value.detach().clone()
                  for key, value in net.state_dict().items()}
        n = 16
        data = {
            "scalars": np.zeros((n, 4), dtype=np.float32),
            "grid": np.zeros((n, 1, 8, 8), dtype=np.float32),
            "econ": np.zeros(n, dtype=np.int64),
            "army": np.zeros(n, dtype=np.int64),
        }

        def fake_metrics(net, data, device="cpu"):
            return {"joint": 0.1, "econ_rate_pred": 0.0,
                    "econ_rate_label": 0.0}

        with mock.patch("rl.real_bc.decision_metrics",
                        side_effect=fake_metrics):
            result = train_stage(net, data, epochs=6, batch=8, val=data,
                                 eval_every=1, patience=1,
                                 baseline_score=0.9)
        self.assertEqual(result["best_epoch"], 0)
        for key, value in net.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]), key)

    def test_allow_regress_keeps_the_best_trained_epoch(self):
        from unittest import mock

        import numpy as np
        from rl.ppo import ActorCritic
        from rl.real_bc import train_stage

        net = ActorCritic(n_scalars=4, in_channels=1, econ_classes=3)
        n = 16
        data = {
            "scalars": np.zeros((n, 4), dtype=np.float32),
            "grid": np.zeros((n, 1, 8, 8), dtype=np.float32),
            "econ": np.zeros(n, dtype=np.int64),
            "army": np.zeros(n, dtype=np.int64),
        }

        def fake_metrics(net, data, device="cpu"):
            return {"joint": 0.1, "econ_rate_pred": 0.0,
                    "econ_rate_label": 0.0}

        with mock.patch("rl.real_bc.decision_metrics",
                        side_effect=fake_metrics):
            result = train_stage(net, data, epochs=3, batch=8, val=data,
                                 eval_every=1, patience=0,
                                 baseline_score=None)
        self.assertEqual(result["best_epoch"], 1)
        self.assertAlmostEqual(result["best_score"], 0.1)


class BuildF1SelectionTests(unittest.TestCase):
    """The kept epoch must be chosen by a score that rewards building."""

    def test_build_f1_can_outrank_a_passive_joint(self):
        from unittest import mock

        import numpy as np
        from rl.ppo import ActorCritic
        from rl.real_bc import train_stage

        net = ActorCritic(n_scalars=4, in_channels=1, econ_classes=3)
        n = 16
        data = {
            "scalars": np.zeros((n, 4), dtype=np.float32),
            "grid": np.zeros((n, 1, 8, 8), dtype=np.float32),
            "econ": np.zeros(n, dtype=np.int64),
            "army": np.zeros(n, dtype=np.int64),
        }
        calls = {"i": 0}

        def fake_metrics(net, data, device="cpu"):
            calls["i"] += 1
            # Passive epochs score high on joint and low on build F1.
            return {"joint": 0.9, "build_f1": 0.1, "econ_rate_pred": 0.0,
                    "econ_rate_label": 0.1}

        with mock.patch("rl.real_bc.decision_metrics",
                        side_effect=fake_metrics):
            result = train_stage(net, data, epochs=3, batch=8, val=data,
                                 eval_every=1, patience=0, baseline_score=0.5,
                                 select="build_f1")
        self.assertEqual(result["select"], "build_f1")
        self.assertEqual(result["best_epoch"], 0)


class RecordingFilterTests(unittest.TestCase):
    """DAgger sessions hold the student's play, not the teacher's."""

    def test_false_disables_every_recording(self):
        from rl.ai_dump import _wants_recordings

        self.assertFalse(_wants_recordings(
            False, "rl/runs/teacher-impossible1/session.jsonl"))

    def test_true_enables_every_recording(self):
        from rl.ai_dump import _wants_recordings

        self.assertTrue(_wants_recordings(
            True, "rl/runs/dagger3/session.jsonl"))

    def test_a_glob_keeps_only_teacher_runs(self):
        from fnmatch import fnmatch

        from rl.ai_dump import _wants_recordings

        def teacher_only(path):
            return fnmatch(str(path).replace("\\", "/"), "*teacher*")

        self.assertTrue(_wants_recordings(
            teacher_only, "rl/runs/teacher-impossible4/session-x.jsonl"))
        self.assertFalse(_wants_recordings(
            teacher_only, "rl/runs/dagger3/session-x.jsonl"))


class AiIntentLabelTests(unittest.TestCase):
    """``dumpai`` rows label the AI's intended build before it completes."""

    def test_planned_building_maps_to_the_extended_econ_space(self):
        row = {"intent": [{"kind": "build", "state": "Active",
                           "planned": "fabricatorT1"}]}
        self.assertEqual(intent_econ(row), 10)
        row = {"intent": [{"kind": "build", "planned": "commandCenter"}]}
        self.assertEqual(intent_econ(row), 11)
        row = {"intent": [{"kind": "build",
                           "planned": "experimentalLandFactory"}]}
        self.assertEqual(intent_econ(row), 15)
        row = {"intent": [{"kind": "build", "planned": "upgradeExtractor"}]}
        self.assertEqual(intent_econ(row), 4)
        row = {"intent": [{"kind": "build", "planned": "extractorT2"}]}
        self.assertEqual(intent_econ(row), 4)
        row = {"intent": [{"kind": "build", "planned": "extractorT3"}]}
        self.assertEqual(intent_econ(row), 4)
        row = {"intent": [{"kind": "build", "planned": "landFactoryT2"}]}
        self.assertEqual(intent_econ(row), 5)
        row = {"intent": [{"kind": "build", "planned": "c_turret_t1"}]}
        self.assertEqual(intent_econ(row), 3)

    def test_active_job_wins_over_a_queued_pre_slot(self):
        row = {"intent": [
            {"kind": "build", "state": "Pre", "planned": "extractorT1"},
            {"kind": "build", "state": "Active", "planned": "airFactory"},
        ]}
        self.assertEqual(intent_econ(row), 7)
        row = {"intent": [
            {"kind": "build", "state": "Pre", "secondary": "mechFactory"}]}
        self.assertEqual(intent_econ(row), 8)
        row = {"intent": [{"kind": "army", "wanted": 3}]}
        self.assertIsNone(intent_econ(row))

    def test_load_intents_sorts_and_skips_broken_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ai-intent.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(
                    {"game_s": 30, "intent": [{"kind": "build"}]}) + "\n")
                handle.write('{"no": "intent"}\n')
                handle.write(json.dumps(
                    {"game_s": 10, "intent": [{"kind": "army"}]}) + "\n")
            rows = load_intents(path)
            self.assertEqual([r["game_s"] for r in rows], [10, 30])

    def test_intent_label_wins_over_a_quiet_completion_diff(self):
        dumps = [
            {"game_s": 5, "team": 0, "units": [
                {"id": 1, "type": "commandCenter", "building": True,
                 "x": 20, "y": 20},
                {"id": 2, "type": "builder", "building": False,
                 "x": 21, "y": 21}],
             "funds": 1000.0},
            {"game_s": 10, "team": 0, "units": [
                {"id": 1, "type": "commandCenter", "building": True,
                 "x": 20, "y": 20},
                {"id": 2, "type": "builder", "building": False,
                 "x": 21, "y": 21}],
             "funds": 1000.0},
        ]
        session = {"map": MAP, "snaps": [
            {"game_s": 5, "own": [mobile(1, "c_tank", 80, 80)]},
            {"game_s": 10, "own": [mobile(1, "c_tank", 80, 80)]}]}
        data = build_dataset(
            dumps, session, team=0, local=0, persist_s=0.0,
            intents=[{"game_s": 8, "team": 0,
                      "intent": [{"kind": "build",
                                  "planned": "fabricatorT1"}]}])
        self.assertEqual(set(data["econ"].tolist()), {10})

    def test_recording_dataset_uses_intent_labels(self):
        from rl.ai_dump import build_recording_dataset

        base = [building(10, "commandCenter", 89, 85),
                mobile(11, "builder", 88, 86)]
        snaps = [{"game_s": t, "own": base}
                 for t in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)]
        data = build_recording_dataset(
            {"map": MAP, "snaps": snaps, "match_id": "m1"},
            intents=[{"game_s": 2.0, "team": 0,
                      "intent": [{"kind": "build",
                                  "planned": "fabricatorT1"}]}])
        self.assertEqual(set(data["econ"].tolist()), {10})


class DatasetGroupTests(unittest.TestCase):
    def test_group_prefix_separates_same_match_ids_from_different_runs(self):
        dumps = [
            {"game_s": 5, "team": 0, "units": [
                {"id": 1, "type": "commandCenter", "building": True,
                 "x": 20, "y": 20}], "funds": 1000.0},
            {"game_s": 10, "team": 0, "units": [
                {"id": 1, "type": "commandCenter", "building": True,
                 "x": 20, "y": 20}], "funds": 1000.0},
        ]
        session = {"map": MAP, "snaps": [
            {"game_s": 5, "own": [mobile(1, "c_tank", 80, 80)]},
            {"game_s": 10, "own": [mobile(1, "c_tank", 80, 80)]}]}
        data = build_dataset(dumps, session, team=0, local=0,
                             group="teacher-a:match-2")
        self.assertEqual(set(data["groups"].tolist()),
                         {"teacher-a:match-2"})
