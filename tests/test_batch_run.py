import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tools import batch_run


class LayoutTests(unittest.TestCase):
    def test_slots_get_distinct_ports_and_directories(self):
        slots = batch_run.layout(4, 41240, "agent/logs-batch", "s1")
        self.assertEqual([s["port"] for s in slots],
                         [41240, 41241, 41242, 41243])
        self.assertEqual([s["admin_dir"] for s in slots],
                         ["agent/logs-batch/01", "agent/logs-batch/02",
                          "agent/logs-batch/03", "agent/logs-batch/04"])
        self.assertEqual(slots[0]["record_dir"], "rl/runs/batch-s1/01")

    def test_instance_command_carries_port_and_admin_directory(self):
        slot = batch_run.layout(1, 41240, "agent/logs-batch", "s1")[0]
        command = batch_run.instance_command(slot)
        self.assertIn("-Port", command)
        self.assertEqual(command[command.index("-Port") + 1], "41240")
        self.assertTrue(command[command.index("-LogDir") + 1]
                        .endswith("agent\\logs-batch\\01")
                        or command[command.index("-LogDir") + 1]
                        .endswith("agent/logs-batch/01"))
        self.assertNotIn("-Visible", command)
        self.assertIn("-Visible", batch_run.instance_command(slot, visible=True))

    def test_loop_command_passes_the_training_flags(self):
        slot = batch_run.layout(2, 41240, "agent/logs-batch", "s1")[1]
        command = batch_run.loop_command(
            slot, takeover=3, skirmish="3 3 map.tmx", teams=2, matches=2,
            max_match_seconds=700.0, checkpoint="rl/runs/a.pt", scripted=None)
        for flag, value in (("--port", "41241"),
                            ("--admin-dir", "agent/logs-batch/02"),
                            ("--record-dir", "rl/runs/batch-s1/02"),
                            ("--takeover", "3"),
                            ("--skirmish", "3 3 map.tmx"),
                            ("--teams", "2"),
                            ("--matches", "2"),
                            ("--max-match-seconds", "700.0"),
                            ("--checkpoint", "rl/runs/a.pt")):
            self.assertEqual(command[command.index(flag) + 1], value)

    def test_loop_command_passes_the_map_pool(self):
        slot = batch_run.layout(1, 41240, "agent/logs-batch", "s1")[0]
        command = batch_run.loop_command(
            slot, takeover=None, skirmish="1 3", teams=None, matches=3,
            max_match_seconds=0.0, checkpoint=None, scripted=None,
            map_pool="a,b")
        self.assertEqual(command[command.index("--map-pool") + 1], "a,b")

    def test_loop_command_omits_optional_flags(self):
        slot = batch_run.layout(1, 41240, "agent/logs-batch", "s1")[0]
        command = batch_run.loop_command(
            slot, takeover=None, skirmish=None, teams=None, matches=1,
            max_match_seconds=0.0, checkpoint=None, scripted=None)
        self.assertNotIn("--takeover", command)
        self.assertNotIn("--skirmish", command)
        self.assertNotIn("--teams", command)


class StopTests(unittest.TestCase):
    def test_stop_without_a_pid_file_reports_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "pids.json"
            out = io.StringIO()
            with redirect_stdout(out):
                code = batch_run.main(["--stop", "--pids", str(missing)])
            self.assertEqual(code, 1)
            self.assertIn("no pid file", out.getvalue())

    def test_stop_removes_the_pid_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pids.json"
            path.write_text(json.dumps([{"index": 0, "port": 41240,
                                         "pid": None, "loop_pid": None}]),
                            encoding="utf-8")
            out = io.StringIO()
            with redirect_stdout(out):
                code = batch_run.main(["--stop", "--pids", str(path)])
            self.assertEqual(code, 0)
            self.assertFalse(path.exists())
            self.assertIn("stopped 1 slots", out.getvalue())


if __name__ == "__main__":
    unittest.main()
