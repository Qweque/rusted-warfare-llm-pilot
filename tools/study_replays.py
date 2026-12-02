"""Turn real ``.replay`` files into human build-order statistics.

Usage::

    python -m tools.study_replays --replay "<path>.replay"
    python -m tools.study_replays --all
    python -m tools.study_replays --replay "<path>" --json rl/runs/replays/x.json

The point is to learn from real players (the user's rule: learn from every
player in the recordings, especially the winners) instead of only from the
hand-built simulator.  For every team the report lists the opening clicks,
economy expansion/upgrade times, unit mix and production per five minutes.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

from rl.replay_data import (
    Replay, format_seconds, parse_replay, ranking, team_summaries,
)

DEFAULT_DIR = r"D:/SteamLibrary/steamapps/common/Rusted Warfare/replays"

# Rough income weight per extractor tier, used to compare expansion curves.
TIER_WEIGHT = {"extractorT1": 1, "t2": 2, "t3": 3}


def _first_n(commands, team: int, limit: int = 18):
    rows = []
    for command in commands:
        if command.team != team:
            continue
        kind = command.kind
        if kind == "move":
            continue
        label = command.order_type or command.action
        rows.append((format_seconds(command.frame), kind, label))
        if len(rows) >= limit:
            break
    return rows


def _extractor_curve(commands, team: int):
    """(time, event) list for extractor builds and upgrades."""
    rows = []
    for command in commands:
        if command.team != team:
            continue
        if command.kind == "build" and command.order_type and \
                "extractor" in command.order_type.lower():
            rows.append((format_seconds(command.frame), "build",
                         command.order_type))
        elif command.kind == "upgrade" and "extractor" in \
                (command.action or "").lower():
            rows.append((format_seconds(command.frame), "upgrade",
                         command.action))
    return rows


def _bucket_lines(summaries: dict[int, dict], team: int):
    buckets = summaries[team]["buckets"]
    out = []
    for bucket in sorted(buckets):
        counts = buckets[bucket]
        out.append(
            f"    {bucket * 5:>3}-{bucket * 5 + 5:<3} min  "
            f"build {counts.get('build', 0):>3}  "
            f"train {counts.get('train', 0):>3}  "
            f"upgrade {counts.get('upgrade', 0):>3}  "
            f"move {counts.get('move', 0):>4}")
    return out


def report(replay: Replay) -> str:
    summaries = team_summaries(replay)
    ranked = dict(ranking(replay))
    lines = [
        f"replay: {os.path.basename(replay.path)}",
        f"frames: {replay.frames} ({replay.frames / 30.0 / 60.0:.1f} min)  "
        f"commands: {len(replay.commands)}  "
        f"players: {sorted(t for t in summaries if t != 255)}",
    ]
    if replay.chats:
        lines.append("chat:")
        for chat in replay.chats[:8]:
            who = chat.get("speaker") or "-"
            lines.append(f"  [{format_seconds(chat['frame'])}] {who}: "
                         f"{(chat.get('text') or '')[:70]}")
    order = [team for team, _ in ranking(replay) if team != 255]
    for team in order:
        data = summaries[team]
        info = ranked.get(team, {})
        lines.append("")
        lines.append(f"=== team {team}  (economy score {info.get('economy', 0)}, "
                     f"trains {info.get('trains', 0)})")
        lines.append(f"  active {format_seconds(data['first_frame'])} - "
                     f"{format_seconds(data['last_frame'])}, "
                     f"{data['commands']} commands, "
                     f"{data['units_seen']} distinct unit ids clicked")
        opening = _first_n(replay.commands, team)
        if opening:
            lines.append("  opening:")
            for at, kind, label in opening:
                lines.append(f"    {at:>6}  {kind:<7} {label}")
        curve = _extractor_curve(replay.commands, team)
        if curve:
            lines.append("  extractor curve:")
            for at, kind, label in curve[:24]:
                lines.append(f"    {at:>6}  {kind:<7} {label}")
            if len(curve) > 24:
                lines.append(f"    ... {len(curve) - 24} more")
        trains = data["trains"].most_common(10)
        if trains:
            lines.append("  unit mix: " + ", ".join(
                f"{name} x{count}" for name, count in trains))
        upgrades = data["upgrades"].most_common(8)
        if upgrades:
            lines.append("  upgrades: " + ", ".join(
                f"{name} x{count}" for name, count in upgrades))
        lines.extend(_bucket_lines(summaries, team))
    lines.append("")
    lines.append("most likely winner (economy, then production, then activity):")
    for team, info in ranking(replay)[:4]:
        if team == 255:
            continue
        lines.append(f"  team {team}: {info}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="append", default=[])
    parser.add_argument("--all", action="store_true",
                        help=f"scan {DEFAULT_DIR}")
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)

    paths = list(args.replay)
    if args.all:
        paths.extend(sorted(glob.glob(os.path.join(DEFAULT_DIR, "*.replay"))))
    if not paths:
        parser.error("give --replay PATH (repeatable) or --all")

    payload = {}
    for path in paths:
        try:
            replay = parse_replay(path)
        except (OSError, ValueError) as exc:
            print(f"skip {path}: {exc}", file=sys.stderr)
            continue
        text = report(replay)
        print(text)
        print()
        payload[os.path.basename(path)] = {
            "frames": replay.frames,
            "commands": len(replay.commands),
            "teams": {
                str(team): {
                    "commands": data["commands"],
                    "builds": dict(data["builds"]),
                    "trains": dict(data["trains"]),
                    "upgrades": dict(data["upgrades"]),
                    "buckets": data["buckets"],
                }
                for team, data in team_summaries(replay).items()
            },
        }
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=1)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
