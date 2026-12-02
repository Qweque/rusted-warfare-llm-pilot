"""Summarise a built-in AI's play from ``ai-dump.jsonl`` (real match, no simulator).

The campaign loop can record the whole enemy team every few seconds through
the read-only ``dump <team>`` admin verb.  That gives what fog never shows:
the AI's building layout, production queues and unit orders.

Usage:
    python tools/ai_study.py rl/runs/skirmish-1v1zu/ai-dump.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load(path):
    # One loader for both recorded shapes: early dumps store the unit list
    # under ``units``; later ones store the Java map
    # ``{"units": [...], "funds": ...}`` there.  ``rl.ai_dump`` unwraps both.
    from rl.ai_dump import load_dumps

    return load_dumps(path)


def first_seen(rows):
    """First time each building type appeared and where."""
    seen = {}
    for row in rows:
        for unit in row["units"]:
            if not unit.get("building"):
                continue
            kind = unit["type"]
            if kind not in seen:
                seen[kind] = (row["game_s"], unit.get("x"), unit.get("y"))
    return seen


def build_timeline(rows):
    """(game_s, number of buildings) samples, one per dump."""
    out = []
    for row in rows:
        buildings = [u for u in row["units"] if u.get("building")]
        out.append((row["game_s"], len(buildings)))
    return out


def production_timeline(rows):
    """What the AI queues, by game time."""
    out = []
    for row in rows:
        queue = collections.Counter()
        for unit in row["units"]:
            for item in unit.get("production_queue") or ():
                queue[item.get("unit_type") or item.get("action") or "?"] += 1
        if queue:
            out.append((row["game_s"], dict(queue)))
    return out


def army_size(rows):
    out = []
    for row in rows:
        mobile = [u for u in row["units"]
                  if not u.get("building") and u.get("type") != "builder"]
        out.append((row["game_s"], len(mobile)))
    return out


def building_layout(rows, game_s=None):
    """Buildings of the sample nearest to ``game_s`` (default: last)."""
    if not rows:
        return []
    row = rows[-1]
    if game_s is not None:
        row = min(rows, key=lambda item: abs(item["game_s"] - game_s))
    return [(u["type"], u.get("x"), u.get("y"))
            for u in row["units"] if u.get("building")]


def orders(rows):
    """Unit waypoints over time, to see attack waves and builders."""
    out = []
    for row in rows:
        for unit in row["units"]:
            order = unit.get("current_order")
            if order:
                out.append((row["game_s"], unit["type"], order))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path")
    ap.add_argument("--every", type=float, default=30.0,
                    help="only print timeline rows at most this far apart")
    args = ap.parse_args(argv)

    rows = load(args.path)
    if not rows:
        print("no dumps", file=sys.stderr)
        return 1
    print(f"{len(rows)} dumps, {rows[0]['game_s']:.0f}-{rows[-1]['game_s']:.0f} s")

    print("\n== first sighting of each building type ==")
    for kind, (game_s, x, y) in sorted(first_seen(rows).items(),
                                       key=lambda item: item[1][0]):
        print(f"{game_s:6.0f} s  {kind:24s} ({x},{y})")

    print("\n== buildings / mobile army per sample ==")
    sizes = dict(army_size(rows))
    last = -1e9
    for game_s, buildings in build_timeline(rows):
        if game_s - last >= args.every:
            print(f"{game_s:6.0f} s  buildings {buildings:3d}  "
                  f"army {sizes.get(game_s, 0):3d}")
            last = game_s

    print("\n== production queues (first 20 samples with any) ==")
    for game_s, queue in production_timeline(rows)[:20]:
        items = ", ".join(f"{k}x{v}" for k, v in sorted(queue.items()))
        print(f"{game_s:6.0f} s  {items}")

    print("\n== final building layout ==")
    for kind, x, y in sorted(building_layout(rows)):
        print(f"  {kind:24s} ({x},{y})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
