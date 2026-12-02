"""Tests for the Impossible-AI ladder sequencing."""

import unittest

from tools.ladder import RUNGS, pick_rungs


class PickRungsTests(unittest.TestCase):
    def test_keeps_ladder_order_regardless_of_request_order(self):
        names = [name for name, _ in pick_rungs("1v5,1v1")]
        self.assertEqual(names, ["1v1", "1v5"])

    def test_unknown_rung_names_are_rejected(self):
        with self.assertRaises(SystemExit):
            pick_rungs("1v1,2v2")

    def test_every_rung_has_a_map_path_and_ai_count(self):
        for name, setup in RUNGS:
            count, difficulty, path = setup.split(" ", 2)
            self.assertTrue(name)
            self.assertEqual(difficulty, "3", "Impossible difficulty")
            self.assertIn("maps/skirmish/", path)
            self.assertTrue(path.endswith(".tmx"))
            self.assertEqual(int(count), int(name.split("v")[1]))


if __name__ == "__main__":
    unittest.main()
