"""Switch Rusted Warfare render settings between training and playing.

Training (``fast``) turns off the parts that only matter to a human watching
the screen — background, clouds, shadows, water effects, anti-aliasing, sound,
autosave — so the engine spends CPU on simulation at high game speed.
Playing (``full``) restores the preferences file saved the first time ``fast``
was applied.

    python tools/render_profile.py fast
    python tools/render_profile.py full

The game reads ``preferences.ini`` at startup and writes it back on exit, so
switch profiles while the game is closed.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

DEFAULT_GAME_DIR = Path(r"D:\SteamLibrary\steamapps\common\Rusted Warfare")
BACKUP_NAME = "preferences.play.ini"

# Only display/audio/autosave keys; nothing that changes game rules.
# Keep highGraphics/renderExtraLayers/line width alone: turning those off hit
# an engine ArrayIndexOutOfBoundsException in the renderer on this install.
FAST_SETTINGS = {
    "autosaving": "false",
    "enableSounds": "false",
    "gameVolume": "0",
    "interfaceVolume": "0",
    "masterVolume": "0",
    "musicVolume": "0",
    # Caps the render loop at the standard refresh rate instead of rendering
    # every free frame.  This is the documented in-game "high refresh rate"
    # toggle, unlike highGraphics/renderExtraLayers which crashed the renderer.
    "highRefreshRate": "false",
    "renderAntiAlias": "false",
    "renderBackground": "false",
    "renderClouds": "false",
    "renderExtraShadows": "false",
    "renderFancyWater": "false",
}


def _read(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def _apply(lines: list[str], settings: dict[str, str]) -> tuple[list[str], int]:
    """Replace ``key:value`` lines, keeping every other line untouched."""
    out: list[str] = []
    seen: set[str] = set()
    for line in lines:
        stripped = line.strip()
        if ":" in stripped and not stripped.startswith("["):
            key = stripped.split(":", 1)[0]
            if key in settings:
                out.append(f"{key}:{settings[key]}")
                seen.add(key)
                continue
        out.append(line)
    for key, value in settings.items():
        if key not in seen:
            out.append(f"{key}:{value}")
    return out, len(seen)


def apply_profile(mode: str, game_dir: Path | None = None) -> str:
    """Apply ``fast`` or ``full``; returns a one-line summary."""
    game_dir = Path(game_dir or os.environ.get("RW_GAME_DIR") or DEFAULT_GAME_DIR)
    prefs = game_dir / "preferences.ini"
    if not prefs.is_file():
        raise FileNotFoundError(f"preferences.ini not found under {game_dir}")
    backup = game_dir / BACKUP_NAME
    mode = mode.lower()
    if mode == "fast":
        if not backup.is_file():
            shutil.copy2(prefs, backup)
        lines, changed = _apply(_read(prefs), FAST_SETTINGS)
        prefs.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return f"render profile fast: {changed} keys set (backup {backup.name})"
    if mode == "full":
        if not backup.is_file():
            return "render profile full: no training backup, nothing to restore"
        shutil.copy2(backup, prefs)
        backup.unlink()
        return "render profile full: restored preferences.ini"
    raise ValueError(f"unknown render profile: {mode}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("fast", "full"))
    ap.add_argument("--game-dir", default=None,
                    help="game install dir (default: RW_GAME_DIR or the Steam path)")
    args = ap.parse_args(argv)
    try:
        print(apply_profile(args.mode, args.game_dir))
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
