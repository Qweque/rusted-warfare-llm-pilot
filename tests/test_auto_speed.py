"""The game speed follows the measured decision period."""

import unittest

from bridge.bot_runner import BotRunner


def make_runner(period, setter, game_speed=100.0, target=2.0,
                speed_min=1.0, speed_max=200.0):
    now = [0.0]
    runner = BotRunner(None, auto_speed=True, game_speed=game_speed,
                       speed_target_s=target, speed_min=speed_min,
                       speed_max=speed_max, speed_setter=setter,
                       clock=lambda: now[0])
    # 16 samples of the same real period, then the controller may act.
    for _ in range(20):
        runner._auto_speed_step(now[0])
        now[0] += period
    return runner


class AutoSpeedTests(unittest.TestCase):
    def test_fast_inference_keeps_a_high_multiplier(self):
        calls = []
        runner = make_runner(0.02, calls.append)  # 2 game s / 0.02 s = 100x
        self.assertEqual(calls, [])
        self.assertAlmostEqual(runner._speed_value, 100.0)

    def test_slow_inference_lowers_the_multiplier(self):
        calls = []
        runner = make_runner(0.04, calls.append)  # 2 / 0.04 = 50x
        self.assertTrue(calls)
        self.assertAlmostEqual(calls[-1], 50.0)
        self.assertAlmostEqual(runner._speed_value, 50.0)
        self.assertAlmostEqual(runner.dedupe_scale, 50.0)

    def test_multiplier_is_clamped_to_the_configured_range(self):
        calls = []
        make_runner(10.0, calls.append)  # 2 / 10 = 0.2x -> min 1x
        self.assertTrue(calls)
        self.assertAlmostEqual(calls[-1], 1.0)


if __name__ == "__main__":
    unittest.main()
