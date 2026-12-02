import json
import os
import tempfile
import unittest

from rl.distill import build_dataset, load_teacher_records


def record(game_s, econ, army, features=True):
    row = {"game_s": game_s, "econ": econ, "army": army}
    if features:
        row["features"] = {"scalars": [0.1] * 24,
                           "grid": [[[0.0] * 8 for _ in range(8)]
                                    for _ in range(5)]}
    return row


class DistillDataTests(unittest.TestCase):
    def test_only_records_with_features_are_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "session-1.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(record(1, 1, 2)) + "\n")
                handle.write(json.dumps(record(2, 3, 4, features=False)) + "\n")
                handle.write("not json\n")
            rows = load_teacher_records([path])
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["econ"], 1)

    def test_dataset_shapes(self):
        data = build_dataset([record(1, 1, 2), record(2, 3, 4)])
        self.assertEqual(data["scalars"].shape, (2, 24))
        self.assertEqual(data["grid"].shape, (2, 5, 8, 8))
        self.assertEqual(data["econ"].tolist(), [1, 3])
        self.assertEqual(data["army"].tolist(), [2, 4])

    def test_malformed_features_are_skipped(self):
        bad = record(1, 1, 2)
        bad["features"]["scalars"] = [0.0] * 5
        data = build_dataset([bad, record(2, 3, 4)])
        self.assertEqual(len(data["econ"]), 1)

    def test_no_records_means_no_dataset(self):
        self.assertIsNone(build_dataset([]))


if __name__ == "__main__":
    unittest.main()
