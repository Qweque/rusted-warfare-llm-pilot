import time
import unittest
from unittest import mock

from pilot import actions, win32


class KeyMapTests(unittest.TestCase):
    def test_known_keys(self):
        self.assertEqual(actions.vk_of("esc"), 0x1B)
        self.assertEqual(actions.vk_of("A"), 0x41)
        self.assertEqual(actions.vk_of("f1"), 0x70)

    def test_unknown_key_rejected(self):
        with self.assertRaises(ValueError):
            actions.vk_of("nope")


class ActionTests(unittest.TestCase):
    def test_expiry(self):
        a = actions.Action("click", {"at": (1, 2)}, valid_until=time.time() - 1)
        self.assertTrue(a.expired())
        b = actions.click((1, 2), valid_until=time.time() + 5)
        self.assertFalse(b.expired())

    def test_json_has_audit_fields(self):
        a = actions.click((10, 20), task_id="t1", basis="frame 42")
        d = a.as_dict()
        for key in ("request_id", "task_id", "basis", "created_at",
                    "valid_until", "success", "latency_ms"):
            self.assertIn(key, d)
        self.assertEqual(d["task_id"], "t1")


class MappingTests(unittest.TestCase):
    def setUp(self):
        self.window = win32.GameWindow(1)
        self.window.client_rect = lambda: (100, 200, 800, 600)

    def test_client_to_screen(self):
        self.assertEqual(self.window.to_screen(0, 0), (100, 200))
        self.assertEqual(self.window.to_screen(799.6, 599.4), (900, 799))

    def test_out_of_bounds_rejected(self):
        with self.assertRaises(ValueError):
            self.window.to_screen(800, 10)
        with self.assertRaises(ValueError):
            self.window.to_screen(-1, 10)


class ExecutorValidationTests(unittest.TestCase):
    def test_bad_point_is_reported_not_raised(self):
        window = win32.GameWindow(1)
        window.client_rect = lambda: (0, 0, 100, 100)
        window.is_foreground = lambda: True
        with mock.patch.object(actions, "LOCK_PATH") as lock, \
                mock.patch.object(actions, "DEFAULT_LOG"):
            lock.parent.mkdir = lambda *a, **k: None
            lock.exists.return_value = False
            lock.write_text = lambda *a, **k: None
            ex = actions.InputExecutor(window=window, log_path=mock.MagicMock())
            result = ex.execute(actions.click((500, 500)))
        self.assertFalse(result.success)
        self.assertIn("outside", result.error)
        self.assertIsNotNone(result.latency_ms)


class LiveWindowTests(unittest.TestCase):
    def test_capture_if_game_is_running(self):
        hwnd = win32.find_window()
        if not hwnd:
            self.skipTest("game window not running")
        window = win32.GameWindow(hwnd)
        if window.client_rect()[2] <= 0 or window.client_rect()[3] <= 0:
            self.skipTest("game window is minimized")
        frame = window.capture()
        self.assertEqual(frame.ndim, 3)
        self.assertEqual(frame.shape[2], 3)
        self.assertGreater(frame.shape[0], 100)


if __name__ == "__main__":
    unittest.main()
