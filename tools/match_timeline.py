"""Print a compact timeline of one recorded real match.

Usage::

    python tools/match_timeline.py rl/runs/skirmish-1v1w/session-*.jsonl --step 25

It reads the raw agent recording (``--record-dir`` output), keeps the match
that fills the file, and prints own buildings/units and visible enemies every
``--step`` game seconds.  Useful for comparing two runs without ad-hoc scripts.
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter


def load(path):
    """Return (map_info, dominant_match_id, snapshots) for one recording."""
    map_info = None
    snaps = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if message.get("type") == "map":
                map_info = message
            elif message.get("type") == "snapshot":
                snaps.append(message)
    if not snaps:
        return map_info, None, []
    counts = Counter(snap.get("match_id") for snap in snaps)
    dominant = max(counts, key=counts.get)
    snaps = [snap for snap in snaps if snap.get("match_id") == dominant]
    snaps.sort(key=lambda snap: (snap.get("game_ms", 0), snap.get("seq", 0)))
    return map_info, dominant, snaps


def timeline(snaps, step=25.0):
    """Yield (game_s, own_buildings, own_units, visible_enemies, funds)."""
    next_at = 0.0
    for snap in snaps:
        game_s = float(snap.get("game_s", 0))
        if game_s + 1e-6 < next_at:
            continue
        next_at = game_s + step
        own = snap.get("own") or []
        buildings = Counter(unit.get("type") for unit in own
                            if unit.get("building"))
        units = Counter(unit.get("type") for unit in own
                        if not unit.get("building"))
        visible = Counter(unit.get("type")
                          for unit in snap.get("visible_enemies") or [])
        funds = (snap.get("team") or {}).get("funds")
        yield int(game_s), buildings, units, visible, funds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", nargs="+",
                        help="session file(s); shell globs are expanded here too")
    parser.add_argument("--step", type=float, default=25.0)
    args = parser.parse_args(argv)

    for pattern in args.recording:
        paths = sorted(glob.glob(pattern)) or [pattern]
        for path in paths:
            map_info, match_id, snaps = load(path)
            if not snaps:
                print(f"{path}: no snapshots")
                continue
            name = (map_info or {}).get("path", "?")
            print(f"== {path} match {match_id} map {name}")
            for game_s, buildings, units, visible, funds in timeline(
                    snaps, args.step):
                buildings_text = ",".join(f"{k}x{v}" for k, v in
                                          sorted(buildings.items())) or "-"
                units_text = ",".join(f"{k}x{v}" for k, v in
                                      sorted(units.items())) or "-"
                visible_text = ",".join(f"{k}x{v}" for k, v in
                                        sorted(visible.items())) or "-"
                money = "-" if funds is None else f"{float(funds):.0f}"
                print(f"{game_s:5d}s funds {money:>5} | bld {buildings_text} "
                      f"| units {units_text} | vis {visible_text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
