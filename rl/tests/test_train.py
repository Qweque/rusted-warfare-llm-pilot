"""Tests for the training rollout wiring."""

import random
import unittest

import numpy as np
import torch

from rl.baselines import SwarmAI
from rl.ppo import ActorCritic
from rl.sim import RtsEnv
from rl.train import collect


class CollectProfileTests(unittest.TestCase):
    """The scripted slot must use the configured built-in-AI stand-in."""

    def test_the_scripted_slot_uses_the_injected_factory(self):
        net = ActorCritic()
        net.eval()
        env = RtsEnv(seed=0, max_time=20.0)
        used = {}

        class Marker(SwarmAI):
            def act(self, env, owner):
                used["act"] = True
                return 0, 0

        collect(env, net, torch.device("cpu"), 10, random.Random(0),
                mix=(0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
                builtin_factory=Marker)

        self.assertTrue(used.get("act"))

    def test_the_scripted_opponent_setup_runs_at_episode_start(self):
        net = ActorCritic()
        net.eval()
        env = RtsEnv(seed=0, max_time=20.0)

        class Seeding(SwarmAI):
            extra_builders = 3

            def act(self, env, owner):
                return 0, 0

        collect(env, net, torch.device("cpu"), 10, random.Random(0),
                mix=(0.0, 0.0, 0.0, 0.0, 0.0, 1.0), builtin_factory=Seeding)

        builders = [u for u in env.units
                    if u.alive and u.owner == 1 and u.kind == "builder"]
        self.assertGreaterEqual(len(builders), 2 + 3)

    def test_self_play_episodes_have_no_scripted_opponent(self):
        net = ActorCritic()
        net.eval()
        env = RtsEnv(seed=0, max_time=6.0)

        class Exploding(SwarmAI):
            def act(self, env, owner):
                raise AssertionError("scripted opponent used in self-play")

        rollout, _, results, _ = collect(
            env, net, torch.device("cpu"), 4, random.Random(0),
            mix=(1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            builtin_factory=Exploding)

        self.assertGreater(len(rollout), 0)
        self.assertTrue(all(winner in (0, 1, None) for winner, _ in results))


if __name__ == "__main__":
    unittest.main()


class CheckpointShapeTests(unittest.TestCase):
    """A checkpoint knows the observation it was trained on."""

    def test_from_state_dict_recovers_the_extended_observation(self):
        from rl.ppo import ActorCritic

        net = ActorCritic(n_scalars=45, in_channels=7)
        clone = ActorCritic.from_state_dict(net.state_dict())
        self.assertEqual(clone.scalar_fc[0].in_features, 45)
        self.assertEqual(clone.conv[0].in_channels, 7)
        clone.load_state_dict(net.state_dict())

    def test_the_simulator_shape_is_still_the_default(self):
        from rl.ppo import ActorCritic

        net = ActorCritic()
        clone = ActorCritic.from_state_dict(net.state_dict())
        self.assertEqual(clone.scalar_fc[0].in_features, 24)
        self.assertEqual(clone.conv[0].in_channels, 5)
        self.assertIsNone(clone.produce)
        self.assertEqual(len(net(torch.zeros(1, 24), torch.zeros(1, 5, 8, 8))), 3)

    def test_the_econ_head_size_survives_a_checkpoint_round_trip(self):
        from rl.ppo import ActorCritic

        net = ActorCritic()
        self.assertEqual(net.econ.out_features, 9)
        clone = ActorCritic.from_state_dict(net.state_dict())
        self.assertEqual(clone.econ.out_features, 9)
        clone.load_state_dict(net.state_dict())

        wide = ActorCritic(econ_classes=10)
        self.assertEqual(wide.econ.out_features, 10)
        clone = ActorCritic.from_state_dict(wide.state_dict())
        self.assertEqual(clone.econ.out_features, 10)
        clone.load_state_dict(wide.state_dict())

    def test_the_production_head_survives_a_checkpoint_round_trip(self):
        from rl.ppo import ActorCritic, act

        net = ActorCritic(n_scalars=45, in_channels=7, produce_classes=7)
        clone = ActorCritic.from_state_dict(net.state_dict())
        self.assertIsNotNone(clone.produce)
        self.assertEqual(clone.produce.out_features, 7)
        clone.load_state_dict(net.state_dict())
        obs = {"scalars": np.zeros(45, dtype=np.float32),
               "grid": np.zeros((7, 8, 8), dtype=np.float32)}
        action, logp, value = act(clone, obs, "cpu")
        self.assertEqual(len(action), 3)
        self.assertIsInstance(logp, float)
        self.assertIsInstance(value, float)


class PolicyUpdateTests(unittest.TestCase):
    def _batch(self, action, logp, value, n_scalars, planes):
        return {
            "scalars": torch.zeros(1, n_scalars),
            "grid": torch.zeros(1, planes, 8, 8),
            "actions": torch.tensor([list(action)]),
            "logp": torch.tensor([logp]),
            "advantages": torch.tensor([1.0]),
            "returns": torch.tensor([value]),
        }

    def test_two_head_update_still_runs(self):
        from rl.ppo import act, update

        net = ActorCritic()
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
        obs = {"scalars": np.zeros(24, dtype=np.float32),
               "grid": np.zeros((5, 8, 8), dtype=np.float32)}
        action, logp, value = act(net, obs, "cpu")
        stats = update(net, optimizer, self._batch(action, logp, value, 24, 5),
                       "cpu", epochs=1, minibatch=1)
        self.assertEqual(stats["updates"], 1)

    def test_three_head_update_trains_the_production_head(self):
        from rl.ppo import act, update

        net = ActorCritic(n_scalars=45, in_channels=7, produce_classes=7,
                          econ_classes=10)
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
        obs = {"scalars": np.zeros(45, dtype=np.float32),
               "grid": np.zeros((7, 8, 8), dtype=np.float32)}
        action, logp, value = act(net, obs, "cpu")
        self.assertEqual(len(action), 3)
        before = [p.detach().clone() for p in net.produce.parameters()]
        stats = update(net, optimizer, self._batch(action, logp, value, 45, 7),
                       "cpu", epochs=1, minibatch=1)
        self.assertEqual(stats["updates"], 1)
        after = [p.detach() for p in net.produce.parameters()]
        self.assertTrue(any(not torch.equal(a, b)
                            for a, b in zip(before, after)))


class KLAnchorTests(unittest.TestCase):
    """PPO must be able to stay near its BC prior while fine-tuning."""

    def _batch(self, action, logp, value, n_scalars=45, planes=7):
        return {
            "scalars": torch.zeros(2, n_scalars),
            "grid": torch.zeros(2, planes, 8, 8),
            "actions": torch.tensor([list(action), list(action)]),
            "logp": torch.tensor([logp, logp]),
            "advantages": torch.tensor([1.0, 1.0]),
            "returns": torch.tensor([value, value]),
        }

    def test_reference_net_is_frozen_and_kl_is_reported(self):
        from rl.ppo import act, update

        net = ActorCritic(n_scalars=45, in_channels=7, produce_classes=7,
                          econ_classes=10)
        ref = ActorCritic(n_scalars=45, in_channels=7, produce_classes=7,
                          econ_classes=10)
        ref.load_state_dict(net.state_dict())
        for p in ref.parameters():
            p.requires_grad_(False)
        obs = {"scalars": np.zeros(45, dtype=np.float32),
               "grid": np.zeros((7, 8, 8), dtype=np.float32)}
        action, logp, value = act(net, obs, "cpu")
        before = [p.detach().clone() for p in ref.parameters()]
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-2)
        stats = update(net, optimizer, self._batch(action, logp, value),
                       "cpu", epochs=2, minibatch=2,
                       ref_net=ref, kl_coef=1.0)
        self.assertIn("kl", stats)
        self.assertGreaterEqual(stats["kl"], 0.0)
        for old, new in zip(before, ref.parameters()):
            self.assertTrue(torch.equal(old, new))

    def test_anchor_keeps_the_policy_closer_to_the_reference(self):
        from rl.ppo import act, update

        def run(kl_coef):
            torch.manual_seed(0)
            net = ActorCritic(n_scalars=45, in_channels=7,
                              produce_classes=7, econ_classes=10)
            ref = ActorCritic(n_scalars=45, in_channels=7,
                              produce_classes=7, econ_classes=10)
            ref.load_state_dict(net.state_dict())
            for p in ref.parameters():
                p.requires_grad_(False)
            obs = {"scalars": np.zeros(45, dtype=np.float32),
                   "grid": np.zeros((7, 8, 8), dtype=np.float32)}
            action, logp, value = act(net, obs, "cpu")
            optimizer = torch.optim.Adam(net.parameters(), lr=1e-2)
            update(net, optimizer, self._batch(action, logp, value, 45, 7),
                   "cpu", epochs=4, minibatch=2,
                   ref_net=ref, kl_coef=kl_coef)
            grid = torch.zeros(1, 7, 8, 8)
            with torch.no_grad():
                cur = net(torch.zeros(1, 45), grid)[0]
                base = ref(torch.zeros(1, 45), grid)[0]
            return float(torch.log_softmax(cur, -1)
                         .sub(torch.log_softmax(base, -1))
                         .sum(-1).exp().mean())

        unanchored = run(0.0)
        anchored = run(50.0)
        self.assertLess(anchored, unanchored)


class ResumeCompatibilityTests(unittest.TestCase):
    """A BC checkpoint with a 9-class economy head must resume into 10."""

    def test_narrow_economy_head_is_padded(self):
        import tempfile
        from pathlib import Path
        from rl.train import load_policy

        old = ActorCritic(n_scalars=45, in_channels=7, econ_classes=9,
                          produce_classes=7)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bc.pt"
            torch.save({"model": old.state_dict(), "iter": 0}, path)
            net = ActorCritic(n_scalars=45, in_channels=7, econ_classes=10,
                              produce_classes=7)
            old_econ, new_econ = load_policy(net, path, torch.device("cpu"))
        self.assertEqual((old_econ, new_econ), (9, 10))
        self.assertTrue(torch.equal(net.econ.weight[:9],
                                    old.econ.weight.detach()))
        self.assertTrue(torch.equal(net.econ.bias[:9],
                                    old.econ.bias.detach()))
        self.assertTrue(torch.isfinite(net.econ.weight[9]).all())
