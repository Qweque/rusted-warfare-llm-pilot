import json
import os
import tempfile
import unittest

from tools.match_timeline import load, timeline


def snap(match_id, game_s, own, enemies=(), funds=0):
    return json.dumps({
        "type": "snapshot", "match_id": match_id, "game_s": game_s,
        "game_ms": game_s * 1000, "seq": game_s,
        "team": {"funds": funds}, "own": list(own),
        "visible_enemies": list(enemies),
    })


class TimelineTests(unittest.TestCase):
    def _write(self, *rows):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "session.jsonl")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"type": "map", "path": "m.tmx",
                                     "width": 20, "height": 20,
                                     "rows": [], "resources": []}) + "\n")
            for row in rows:
                handle.write(row + "\n")
        return path

    def test_keeps_the_dominant_match_and_buckets_by_step(self):
        building = {"type": "landFactory", "building": True}
        tank = {"type": "c_tank", "building": False}
        path = self._write(
            snap("old", 500, []),
            snap("new", 0, [building], funds=100),
            snap("new", 10, [building, tank], funds=200),
            snap("new", 30, [building], [tank], funds=300),
            snap("new", 35, [building, tank, tank], funds=400),
        )

        _map_info, match_id, snaps = load(path)
        self.assertEqual(match_id, "new")
        rows = list(timeline(snaps, step=25))

        self.assertEqual([r[0] for r in rows], [0, 30])
        self.assertEqual(rows[0][1], {"landFactory": 1})
        self.assertEqual(rows[0][3], {})
        self.assertEqual(rows[1][2], {})
        self.assertEqual(rows[1][3], {"c_tank": 1})
        self.assertEqual(rows[1][4], 300)

    def test_no_snapshots(self):
        path = self._write()
        self.assertEqual(load(path)[2], [])


if __name__ == "__main__":
    unittest.main()
