"""Start the pilot game instance (replaces restart_pilot_game.ps1 for scripts).

Environment switches:
    RW_RENDER=fast|full   fast = training render profile (default full)
    RW_VISIBLE=1|0        show the game window (default 1)
    RW_PORT=41236         agent port
    RW_GAME_DIR=...       game install dir
    RW_LOG_DIR=...        agent/admin directory (default agent/logs-bot)
    RW_KILL_EXISTING=0    keep other pilot instances (run a second client)

    python tools/start_pilot.py

``fast`` writes the low-graphics/audio/autosave preferences before the game
starts, so the engine has more CPU for simulation at high game speed.  Run
``python tools/render_profile.py full`` (or this tool with RW_RENDER=full)
when you want to play yourself again.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.render_profile import DEFAULT_GAME_DIR, apply_profile  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def _pilot_pids() -> list[int]:
    ps = (
        "Get-CimInstance Win32_Process -Filter \"Name='java.exe'\" | "
        "Where-Object { $_.CommandLine -like '*rw-rebuild-agent-pilot.jar*' } | "
        "ForEach-Object { $_.ProcessId }"
    )
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, text=True, timeout=20)
    except Exception:
        return []
    return [int(part) for part in out.stdout.split() if part.strip().isdigit()]


def main() -> int:
    game = Path(os.environ.get("RW_GAME_DIR") or DEFAULT_GAME_DIR)
    java = game / "jvm64" / "bin" / "java.exe"
    if not java.is_file():
        print(f"game JVM not found: {java}", file=sys.stderr)
        return 1

    mode = os.environ.get("RW_RENDER", "full").lower()
    try:
        print(apply_profile(mode, game), flush=True)
    except (FileNotFoundError, ValueError) as exc:
        print(f"render profile: {exc}", file=sys.stderr)
        return 1

    restart = os.environ.get("RW_KILL_EXISTING", "1") != "0"
    if restart:
        pids = _pilot_pids()
        for pid in pids:
            subprocess.run(["taskkill", "/PID", str(pid), "/F"],
                           capture_output=True, text=True)
        if pids:
            print(f"stopped pilot instance(s): {pids}", flush=True)
            import time
            time.sleep(3)

    jar = REPO / "agent" / "dist" / "rw-rebuild-agent-pilot.jar"
    next_jar = REPO / "agent" / "dist" / "rw-rebuild-agent-next.jar"
    if restart and next_jar.is_file():
        shutil.copy2(next_jar, jar)

    # The agent runs with the game dir as cwd, so a relative admin dir would
    # land inside the game install; always hand it an absolute path.
    log_dir = Path(os.environ.get("RW_LOG_DIR")
                   or (REPO / "agent" / "logs-bot")).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    port = os.environ.get("RW_PORT", "41236")
    snapshot_ms = os.environ.get("RW_SNAPSHOT_MS", "33")
    opts = (f"log={log_dir / 'rw-rebuild-agent.log'},port={port},"
            f"adminDir={log_dir},allowMultiplayer=true,snapshotMs={snapshot_ms}")
    args = [
        str(java),
        f"-javaagent:{jar}={opts}",
        "-Xmx1000M",
        "-Dfile.encoding=UTF-8",
        "-Djava.library.path=.",
        "-cp", "game-lib.jar;libs/*",
        "com.corrodinggames.rts.java.Main",
    ]
    creationflags = 0
    if os.environ.get("RW_VISIBLE", "1") != "0":
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    stdout = open(log_dir / "game-stdout.log", "ab", buffering=0)
    stderr = open(log_dir / "game-stderr.log", "ab", buffering=0)
    proc = subprocess.Popen(args, cwd=str(game), stdout=stdout, stderr=stderr,
                            creationflags=creationflags, close_fds=True)
    print(f"pid={proc.pid} port={port} render={mode}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
