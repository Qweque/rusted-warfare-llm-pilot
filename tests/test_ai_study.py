import json
import os
import tempfile
import unittest

from tools.ai_study import (army_size, building_layout, build_timeline,
                            first_seen, load, production_timeline)


def dump(game_s, units):
    return {"game_s": game_s, "team": 1, "units": units}


def building(uid, kind, x, y, queue=None):
    row = {"id": uid, "type": kind, "building": True, "x": x, "y": y}
    if queue is not None:
        row["production_queue"] = queue
    return row


def mobile(uid, kind, x, y):
    return {"id": uid, "type": kind, "building": False, "x": x, "y": y}


class AiStudyTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dump(10, [building(1, "commandCenter", 20, 20),
                      mobile(2, "builder", 21, 21)]),
            dump(20, [building(1, "commandCenter", 20, 20),
                      building(3, "landFactory", 22, 22,
                               queue=[{"unit_type": "c_tank", "count": 1}]),
                      mobile(2, "builder", 21, 21),
                      mobile(4, "c_tank", 30, 30)]),
            dump(30, [building(1, "commandCenter", 20, 20),
                      building(3, "landFactory", 22, 22),
                      building(5, "airFactory", 24, 20),
                      mobile(4, "c_tank", 40, 40)]),
        ]

    def test_first_seen_keeps_the_earliest_time_and_position(self):
        seen = first_seen(self.rows)
        self.assertEqual(seen["commandCenter"], (10, 20, 20))
        self.assertEqual(seen["landFactory"], (20, 22, 22))
        self.assertEqual(seen["airFactory"], (30, 24, 20))

    def test_build_timeline_counts_buildings_only(self):
        self.assertEqual(build_timeline(self.rows), [(10, 1), (20, 2), (30, 3)])

    def test_army_size_skips_buildings_and_builders(self):
        self.assertEqual([n for _g, n in army_size(self.rows)], [0, 1, 1])

    def test_production_timeline_reads_factory_queues(self):
        rows = production_timeline(self.rows)
        self.assertEqual(rows[0][0], 20)
        self.assertEqual(rows[0][1], {"c_tank": 1})

    def test_building_layout_uses_the_nearest_sample(self):
        layout = building_layout(self.rows, game_s=20)
        self.assertEqual(sorted(kind for kind, _x, _y in layout),
                         ["commandCenter", "landFactory"])

    def test_load_sorts_by_game_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "d.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                for row in reversed(self.rows):
                    handle.write(json.dumps(row) + "\n")
            self.assertEqual([r["game_s"] for r in load(path)], [10, 20, 30])

    def test_load_unwraps_the_java_map_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "d.jsonl")
            row = {"game_s": 5, "team": 1,
                   "units": {"units": [building(1, "commandCenter", 20, 20)],
                             "funds": 800.0}}
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            loaded = load(path)
            self.assertEqual(len(loaded[0]["units"]), 1)
            self.assertEqual(loaded[0]["units"][0]["type"], "commandCenter")


if __name__ == "__main__":
    unittest.main()
