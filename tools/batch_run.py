"""Launch several independent game instances and one campaign loop per instance.

Each slot gets its own agent port and admin directory, so the matches are fully
independent (no multiplayer, no shared command channel).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAP = "maps/skirmish/[p2]Dire_Straight (2p) [by uber].tmx"


def layout(count: int, base_port: int, base_dir: str, stamp: str) -> list[dict]:
    return [
        {
            "index": index,
            "port": base_port + index,
            "admin_dir": f"{base_dir}/{index + 1:02d}",
            "record_dir": f"rl/runs/batch-{stamp}/{index + 1:02d}",
        }
        for index in range(count)
    ]


def instance_command(slot: dict, *, visible: bool = False) -> list[str]:
    command = [
        "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
        "-File", str(ROOT / "tools" / "launch_instance.ps1"),
        "-Port", str(slot["port"]),
        "-LogDir", str((ROOT / slot["admin_dir"]).resolve()),
    ]
    if visible:
        command.append("-Visible")
    return command


def loop_command(slot: dict, *, takeover: int | None, skirmish: str | None,
                 teams: int | None, matches: int, max_match_seconds: float,
                 checkpoint: str | None, scripted: str | None,
                 map_pool: str | None = None) -> list[str]:
    command = [
        sys.executable, "-m", "tools.campaign_loop",
        "--port", str(slot["port"]),
        "--admin-dir", slot["admin_dir"],
        "--record-dir", slot["record_dir"],
        "--log-dir", slot["record_dir"] + "-bot",
        "--matches", str(matches),
        "--max-match-seconds", str(max_match_seconds),
    ]
    if takeover is not None:
        command += ["--takeover", str(takeover)]
    if skirmish:
        command += ["--skirmish", skirmish]
    if map_pool:
        command += ["--map-pool", map_pool]
    if teams is not None:
        command += ["--teams", str(teams)]
    if checkpoint:
        command += ["--checkpoint", checkpoint]
    if scripted:
        command += ["--scripted", scripted]
    return command


def wait_for_agent(admin_dir: Path, timeout_s: float) -> bool:
    status = admin_dir / "ai-mode.status"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if status.exists():
            return True
        time.sleep(0.5)
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--base-port", type=int, default=41240)
    ap.add_argument("--base-dir", default="agent/logs-batch")
    ap.add_argument("--stamp", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--takeover", type=int, default=None)
    ap.add_argument("--skirmish", default=f"1 3 {MAP}")
    ap.add_argument("--map-pool", default=None,
                    help="comma-separated maps rotated across matches; passed "
                         "through to every campaign_loop")
    ap.add_argument("--teams", type=int, default=None)
    ap.add_argument("--matches", type=int, default=1)
    ap.add_argument("--max-match-seconds", type=float, default=0.0)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--scripted", default=None)
    ap.add_argument("--visible", action="store_true")
    ap.add_argument("--stop", action="store_true",
                    help="stop the instances recorded in --pids")
    ap.add_argument("--pids", default="agent/logs-batch/pids.json")
    args = ap.parse_args(argv)

    pids_path = Path(args.pids)
    if args.stop:
        if not pids_path.exists():
            print(f"no pid file: {pids_path}", flush=True)
            return 1
        items = json.loads(pids_path.read_text(encoding="utf-8"))
        for item in items:
            for key in ("pid", "loop_pid"):
                if item.get(key):
                    subprocess.run(["powershell", "-NoProfile", "-Command",
                                    f"Stop-Process -Id {item[key]} -Force "
                                    "-ErrorAction SilentlyContinue"], check=False)
        pids_path.unlink()
        print(f"stopped {len(items)} slots", flush=True)
        return 0

    slots = layout(args.count, args.base_port, args.base_dir, args.stamp)
    records = []
    for slot in slots:
        admin_dir = ROOT / slot["admin_dir"]
        admin_dir.mkdir(parents=True, exist_ok=True)
        status = admin_dir / "ai-mode.status"
        if status.exists():
            status.unlink()
        subprocess.Popen(instance_command(slot, visible=args.visible),
                         cwd=ROOT, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
        records.append(slot)

    for slot in records:
        if not wait_for_agent(ROOT / slot["admin_dir"], timeout_s=90.0):
            raise SystemExit(f"agent did not start: {slot['admin_dir']}")

    processes = []
    for slot in records:
        record_dir = ROOT / slot["record_dir"]
        record_dir.mkdir(parents=True, exist_ok=True)
        log = open(record_dir / "loop.out", "w", encoding="utf-8")
        command = loop_command(
            slot, takeover=args.takeover, skirmish=args.skirmish,
            teams=args.teams, matches=args.matches,
            max_match_seconds=args.max_match_seconds,
            checkpoint=args.checkpoint, scripted=args.scripted,
            map_pool=args.map_pool)
        processes.append({
            **slot, "loop_pid": subprocess.Popen(command, cwd=ROOT, stdout=log,
                                                  stderr=subprocess.STDOUT).pid,
            "pid": game_pid(ROOT / slot["admin_dir"]),
        })

    pids_path.parent.mkdir(parents=True, exist_ok=True)
    pids_path.write_text(json.dumps(processes, indent=2), encoding="utf-8")
    for slot in processes:
        print(f"slot {slot['index'] + 1}: port {slot['port']} "
              f"record {slot['record_dir']}", flush=True)
    return 0


def game_pid(admin_dir: Path):
    """The java pid whose command line carries this admin directory."""
    probe = (
        "Get-CimInstance Win32_Process -Filter \"Name='java.exe'\" | "
        "Where-Object { $_.CommandLine -like '*" + str(admin_dir) + "*' } | "
        "Select-Object -First 1 -ExpandProperty ProcessId"
    )
    result = subprocess.run(["powershell", "-NoProfile", "-Command", probe],
                            capture_output=True, text=True, check=False)
    try:
        return int(result.stdout.strip())
    except ValueError:
        return None


if __name__ == "__main__":
    raise SystemExit(main())
