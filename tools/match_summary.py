"""Summarise one recorded match: both sides' production, builds and end state.

Usage: python -m tools.match_summary rl/runs/show50-r67 [--bot rl/runs/show50-r67-bot]

Team 0 actions come from the bot's session log; team 1's build intents come
from ``ai-intent.jsonl``; both end compositions come from ``ai-dump.jsonl``.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
from pathlib import Path


def _rows(path: Path):
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except ValueError:
                    continue
    except OSError:
        return


def bot_actions(log_dir: Path):
    trains: collections.Counter = collections.Counter()
    builds: collections.Counter = collections.Counter()
    upgrades: collections.Counter = collections.Counter()
    files = sorted(log_dir.glob("session-*.jsonl"))
    for path in files:
        for row in _rows(path):
            for action in row.get("actions") or ():
                kind = action.get("kind")
                name = action.get("unit_type") or action.get("building")
                if kind == "train":
                    trains[name] += 1
                elif kind == "build":
                    builds[name] += 1
                elif kind == "upgrade":
                    upgrades[name] += 1
    return trains, builds, upgrades


def ai_intents(record_dir: Path):
    builds: collections.Counter = collections.Counter()
    for row in _rows(record_dir / "ai-intent.jsonl"):
        for entry in row.get("intent") or ():
            if entry.get("kind") != "build":
                continue
            planned = entry.get("planned") or entry.get("secondary")
            if planned:
                builds[str(planned)] += 1
    return builds


def final_units(record_dir: Path):
    last = {}
    for row in _rows(record_dir / "ai-dump.jsonl"):
        last[row.get("team")] = row
    out = {}
    for team, row in last.items():
        units = collections.Counter()
        for unit in (row.get("units") or {}).get("units", ()):
            units[unit.get("type")] += 1
        out[team] = (row.get("game_s"), (row.get("units") or {}).get("funds"),
                     units)
    return out


def peak_buildings(record_dir: Path):
    """Largest per-type building count seen per team (build proxy for team 1)."""
    peak = {}
    for row in _rows(record_dir / "ai-dump.jsonl"):
        team = row.get("team")
        counts = collections.Counter()
        for unit in (row.get("units") or {}).get("units", ()):
            if unit.get("building"):
                counts[unit.get("type")] += 1
        current = peak.setdefault(team, collections.Counter())
        for name, count in counts.items():
            current[name] = max(current[name], count)
    return peak


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("record_dir", type=Path)
    parser.add_argument("--bot", type=Path, default=None,
                        help="bot log dir (defaults to <record_dir>-bot)")
    args = parser.parse_args(argv)
    bot_dir = args.bot or Path(str(args.record_dir) + "-bot")

    trains, builds, upgrades = bot_actions(bot_dir)
    print("== team 0 (bot) actions ==")
    print("train:", dict(trains.most_common()))
    print("build:", dict(builds.most_common()))
    print("upgrade:", dict(upgrades.most_common()))

    print("== team 1 (built-in AI) build intents ==")
    print(dict(ai_intents(args.record_dir).most_common()))

    print("== peak buildings ==")
    for team, counts in sorted(peak_buildings(args.record_dir).items()):
        print(team, dict(counts.most_common()))

    print("== final holdings ==")
    for team, (game_s, funds, units) in sorted(final_units(args.record_dir).items()):
        print(f"team {team} t={game_s} funds={funds}")
        print(" ", dict(units.most_common()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
