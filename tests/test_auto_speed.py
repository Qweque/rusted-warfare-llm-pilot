"""The game speed follows how much game time each decision advances."""

import unittest

from bridge.bot_runner import BotRunner


def run_steps(step, setter, game_speed=100.0, target=2.0,
              speed_min=1.0, speed_max=200.0):
    runner = BotRunner(None, auto_speed=True, game_speed=game_speed,
                       speed_target_s=target, speed_min=speed_min,
                       speed_max=speed_max, speed_setter=setter,
                       clock=lambda: 0.0)
    game_s = 0.0
    for _ in range(100):
        runner._auto_speed_step(game_s)
        game_s += step
    return runner


class AutoSpeedTests(unittest.TestCase):
    def test_two_game_seconds_per_decision_keeps_the_multiplier(self):
        calls = []
        runner = run_steps(2.0, calls.append)
        self.assertEqual(calls, [])
        self.assertAlmostEqual(runner._speed_value, 100.0)

    def test_slow_inference_lowers_the_multiplier(self):
        calls = []
        runner = run_steps(4.0, calls.append)  # 4 game s/decision -> 100/√2
        self.assertTrue(calls)
        self.assertAlmostEqual(calls[-1], 100.0 / 2 ** 0.5)
        self.assertAlmostEqual(runner.dedupe_scale, runner._speed_value)

    def test_fast_inference_raises_the_multiplier(self):
        calls = []
        run_steps(0.5, calls.append)  # 0.5 game s/decision -> +40%
        self.assertTrue(calls)
        self.assertAlmostEqual(calls[-1], 140.0)


if __name__ == "__main__":
    unittest.main()
