"""Tests for the training/playing render profile switch."""

import tempfile
import unittest
from pathlib import Path

from tools.render_profile import BACKUP_NAME, apply_profile


ORIGINAL = """[settings]
highGraphics:true
renderClouds:true
enableSounds:true
musicVolume:0.25
autosaving:true
networkPort:5123
"""


class RenderProfileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / "preferences.ini").write_text(ORIGINAL, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_fast_sets_display_keys_and_keeps_others(self):
        apply_profile("fast", self.dir)
        text = (self.dir / "preferences.ini").read_text(encoding="utf-8")
        self.assertIn("highGraphics:false", text)
        self.assertIn("renderClouds:false", text)
        self.assertIn("enableSounds:false", text)
        self.assertIn("autosaving:false", text)
        self.assertIn("networkPort:5123", text)  # not a render key
        self.assertTrue((self.dir / BACKUP_NAME).is_file())

    def test_full_restores_the_original_file(self):
        apply_profile("fast", self.dir)
        apply_profile("full", self.dir)
        text = (self.dir / "preferences.ini").read_text(encoding="utf-8")
        self.assertEqual(text, ORIGINAL)
        self.assertFalse((self.dir / BACKUP_NAME).exists())

    def test_full_without_backup_is_a_no_op(self):
        before = (self.dir / "preferences.ini").read_text(encoding="utf-8")
        apply_profile("full", self.dir)
        self.assertEqual(
            (self.dir / "preferences.ini").read_text(encoding="utf-8"), before)


if __name__ == "__main__":
    unittest.main()
