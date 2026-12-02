"""Replay recorded snapshots through plan_actions for offline analysis.

Not a test: feeds real recorded observations back into the planner and prints
the resulting commands, so a behaviour change can be checked against the exact
snapshot that exposed the bug.  Usage:

    python tools/replay_plan.py <session.jsonl> <game_s> [econ] [army]
"""
import json
import sys

sys.path.insert(0, ".")

import bridge.action_mapping as am
from bridge.rts.game_link import GameLink


def _snapshot_units(link, raw):
    out = []
    for d in raw or ():
        if not isinstance(d, dict):
            continue
        try:
            out.append(link._unit(d))
        except Exception:
            pass
    return tuple(out)


class _Obs:
    pass


def load_snapshot(path, target_s):
    best = None
    for line in open(path, encoding="utf-8"):
        try:
            d = json.loads(line)
        except Exception:
            continue
        g = d.get("game_s")
        if not isinstance(g, (int, float)) or "own" not in d:
            continue
        if best is None or abs(g - target_s) < abs(best.get("game_s", 1e9) - target_s):
            best = d
    return best


def load_map(path):
    """The complete map message (the snapshot only carries width/height)."""
    for line in open(path, encoding="utf-8"):
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("type") == "map" and d.get("rows"):
            return d
    return None


def main(argv):
    path = argv[0]
    target_s = float(argv[1])
    econ = int(argv[2]) if len(argv) > 2 else 0
    army = int(argv[3]) if len(argv) > 3 else 3
    produce = int(argv[4]) if len(argv) > 4 else None
    snap = load_snapshot(path, target_s)
    if snap is None:
        print("no snapshot near", target_s)
        return 1
    link = GameLink()
    obs = _Obs()
    obs.own = _snapshot_units(link, snap.get("own"))
    obs.enemies = _snapshot_units(link, snap.get("visible_enemies"))
    obs.allies = ()
    obs.game_s = snap.get("game_s", 0.0)
    obs.funds = float((snap.get("team") or {}).get("funds") or 0.0)
    obs.map = load_map(path) or snap.get("map")
    mob = [u for u in obs.own if not getattr(u, "building", False)]
    air = [u for u in obs.enemies if getattr(u, "domain", "") == "air"]
    print("t=%.1f own=%d mobile=%d enemies=%d enemy_air=%d funds=%.0f econ=%d army=%d produce=%s"
          % (snap["game_s"], len(obs.own), len(mob), len(obs.enemies),
             len(air), obs.funds, econ, army, produce))
    plan = am.plan_actions(obs, obs.map, econ, army, produce=produce)
    kinds = {}
    for cmd in plan:
        kinds[cmd.get("kind")] = kinds.get(cmd.get("kind"), 0) + 1
    print("commands:", kinds)
    for cmd in plan:
        if cmd.get("kind") == "train":
            print("  train", cmd.get("unit_type"), "from", cmd.get("factory"))
        elif cmd.get("kind") in ("build", "upgrade"):
            print("  %s %s @(%s,%s)" % (cmd.get("kind"), cmd.get("building"),
                                         cmd.get("x"), cmd.get("y")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
