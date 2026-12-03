"""Hard-cap the training processes at a share of total CPU (Windows).

The game processes go into one job object with CPU rate control, and each bot
process is pinned to its own logical core, so four parallel training streams
stay under a CPU ceiling.  New matching processes are added every few
seconds.  Keep this process alive: closing it releases the cap.

    python tools/cpu_wall.py --percent 50

``--percent`` is the game processes' share of the whole machine; the bots get
``--bot-cores`` logical cores each (default 1), so the practical total is
``percent + bots * 100 / cores``.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import os
import subprocess
import sys
import time

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION = 15
CPU_RATE_CONTROL_ENABLE = 0x1
CPU_RATE_CONTROL_HARD_CAP = 0x4

PROCESS_TERMINATE = 0x0001
PROCESS_SET_QUOTA = 0x0100
PROCESS_SET_INFORMATION = 0x0200
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


class CpuRateInfo(ctypes.Structure):
    _fields_ = [("ControlFlags", wt.DWORD), ("CpuRate", wt.DWORD)]


def create_job(percent: float) -> int:
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    info = CpuRateInfo()
    info.ControlFlags = CPU_RATE_CONTROL_ENABLE | CPU_RATE_CONTROL_HARD_CAP
    info.CpuRate = max(100, min(10000, int(percent * 100)))
    if not kernel32.SetInformationJobObject(
            job, JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION,
            ctypes.byref(info), ctypes.sizeof(info)):
        raise ctypes.WinError(ctypes.get_last_error())
    return job


def _open(pid: int, access: int) -> int | None:
    handle = kernel32.OpenProcess(access, False, pid)
    return handle or None


def assign(job: int, pid: int) -> str:
    handle = _open(pid, PROCESS_TERMINATE | PROCESS_SET_QUOTA
                   | PROCESS_QUERY_LIMITED_INFORMATION)
    if not handle:
        return f"pid {pid}: open failed ({ctypes.get_last_error()})"
    try:
        if not kernel32.AssignProcessToJobObject(job, handle):
            return f"pid {pid}: job assign failed ({ctypes.get_last_error()})"
        return f"pid {pid}: in job"
    finally:
        kernel32.CloseHandle(handle)


def pin(pid: int, core: int, count: int = 1) -> str:
    handle = _open(pid, PROCESS_SET_INFORMATION | PROCESS_QUERY_LIMITED_INFORMATION)
    if not handle:
        return f"pid {pid}: open failed ({ctypes.get_last_error()})"
    mask = ((1 << max(1, count)) - 1) << core
    try:
        if not kernel32.SetProcessAffinityMask(handle, mask):
            return f"pid {pid}: affinity failed ({ctypes.get_last_error()})"
        return f"pid {pid}: core {core} ({count})"
    finally:
        kernel32.CloseHandle(handle)


def _pids(name_like: str, cmd_like: str) -> list[int]:
    ps = (
        "Get-CimInstance Win32_Process | Where-Object { "
        f"$_.Name -like '{name_like}' -and $_.CommandLine -like '*{cmd_like}*' "
        "} | ForEach-Object { $_.ProcessId }"
    )
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, text=True, timeout=30)
    except Exception:
        return []
    return [int(p) for p in out.stdout.split() if p.strip().isdigit()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--percent", type=float, default=50.0,
                    help="game processes' CPU ceiling (percent of whole machine)")
    ap.add_argument("--bot-cores", type=int, default=1,
                    help="logical cores pinned per bot process (0 = leave alone)")
    ap.add_argument("--interval", type=float, default=10.0,
                    help="seconds between scans for new processes")
    args = ap.parse_args(argv)
    if sys.platform != "win32":
        print("cpu_wall is Windows-only", file=sys.stderr)
        return 1
    cores = os.cpu_count() or 4
    job = create_job(args.percent)
    print(f"cpu wall: games {args.percent:g}%, bots {args.bot_cores} core(s) each "
          f"of {cores}", flush=True)
    games: set[int] = set()
    bots: dict[int, int] = {}
    next_core = max(0, cores - 8)
    try:
        while True:
            for pid in _pids("java.exe", "rw-rebuild-agent"):
                if pid not in games:
                    games.add(pid)
                    print(assign(job, pid), flush=True)
            step = max(1, args.bot_cores)
            for pid in _pids("python*", "campaign_loop.py"):
                if pid in bots:
                    continue
                core = (next_core + len(bots) * step) % cores
                bots[pid] = core
                print(pin(pid, core, step) if args.bot_cores else
                      f"pid {pid}: left unpinned", flush=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("cpu wall released", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
