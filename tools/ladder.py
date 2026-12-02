"""Play an Impossible-AI ladder (1v1 -> 1v3 -> 1v5) with one checkpoint.

Each rung is one ``tools/campaign_loop.py --skirmish`` run; the loop already
starts the next match, records it and returns to the menu, so the ladder only
has to sequence the rungs and collect the ``results.jsonl`` lines:

    python tools/ladder.py --checkpoint rl/runs/ppo_human3/play.pt \
        --rungs 1v1,1v3,1v5 --matches 2

Records land in ``rl/runs/ladder-<stamp>/<rung>/``.  Matches are never sped
up: a rung ends only when the game ends it (victory, defeat, or the score
screen).  Only a win is progress: a rung is scored by how often every enemy
unit and building was destroyed, not by how long the bot survived.  A match
that ends without a winner is unfinished and never counted as a result.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RUNGS = [
    ("1v1", "1 3 maps/skirmish/[p2]Dire_Straight (2p) [by uber].tmx"),
    ("1v2", "2 3 maps/skirmish/[p3]King of the Middle (3p).tmx"),
    ("1v3", "3 3 maps/skirmish/[p4]Desert (4p).tmx"),
    ("1v5", "5 3 maps/skirmish/[p6]Crossing (6p).tmx"),
]


def pick_rungs(names: str) -> list[tuple[str, str]]:
    """Return the requested rungs in ladder order; raise on unknown names."""
    wanted = {item.strip() for item in names.split(",") if item.strip()}
    table = dict(RUNGS)
    unknown = sorted(name for name in wanted if name not in table)
    if unknown:
        raise SystemExit(f"unknown rung(s): {', '.join(unknown)}; "
                         f"choose from {', '.join(table)}")
    return [(name, setup) for name, setup in RUNGS if name in wanted]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=41236)
    ap.add_argument("--admin-dir", default="agent/logs-bot")
    ap.add_argument("--checkpoint", default="rl/runs/ppo_human3/play.pt")
    ap.add_argument("--rungs", default="1v1,1v3,1v5")
    ap.add_argument("--matches", type=int, default=1,
                    help="matches per rung")
    ap.add_argument("--root", default=None,
                    help="run root (default rl/runs/ladder-<stamp>)")
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--extra", default="",
                    help="extra arguments appended to campaign_loop")
    args = ap.parse_args(argv)

    root = Path(args.root or time.strftime("rl/runs/ladder-%Y%m%d-%H%M%S"))
    rungs = pick_rungs(args.rungs)
    summaries: list[dict] = []
    for name, setup in rungs:
        record_dir = root / name
        log_dir = root / f"{name}-bot"
        command = [
            sys.executable, "tools/campaign_loop.py",
            "--port", str(args.port),
            "--admin-dir", args.admin_dir,
            "--checkpoint", args.checkpoint,
            "--skirmish", setup,
            "--matches", str(args.matches),
            "--record-dir", str(record_dir),
            "--log-dir", str(log_dir),
            "--interval", str(args.interval),
        ]
        if args.extra:
            command.extend(args.extra.split())
        print(f"== rung {name}: {setup}", flush=True)
        code = subprocess.call(command)
        result_file = record_dir / "results.jsonl"
        rows = []
        if result_file.exists():
            rows = [json.loads(line) for line in
                    result_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        wins = sum(1 for row in rows if row.get("result") == "won")
        losses = sum(1 for row in rows if row.get("result") == "defeated")
        unfinished = len(rows) - wins - losses
        rate = (wins / len(rows)) if rows else 0.0
        summaries.append({"rung": name, "exit": code, "matches": len(rows),
                          "wins": wins, "losses": losses,
                          "unfinished": unfinished, "win_rate": rate})
        print(f"   {name}: exits={code} wins={wins} losses={losses} "
              f"unfinished={unfinished} of {len(rows)} "
              f"(win rate {rate:.0%})", flush=True)

    print("\n== ladder summary ==", flush=True)
    for row in summaries:
        print(f"  {row['rung']:<4} wins {row['wins']}  losses {row['losses']}  "
              f"unfinished {row['unfinished']}  win rate {row['win_rate']:.0%}  "
              f"matches {row['matches']}", flush=True)
    print(f"records: {root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
