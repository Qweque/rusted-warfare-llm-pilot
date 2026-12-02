"""Push all mobile units at a grid point using the read/operate API.

Thin wrapper over ``bridge.pilot_api.Pilot``; kept for quick manual checks.

Usage:
    python tools/push_army.py --target 33 12 [--port 41234] [--include-builders]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bridge.pilot_api import Pilot

ADMIN = Path(__file__).resolve().parent.parent / "agent" / "logs"


def release_takeover(timeout_s: float = 10.0) -> str:
    import time

    (ADMIN / "ai-mode.request").write_text("release", encoding="utf-8")
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        time.sleep(0.5)
        try:
            text = (ADMIN / "ai-mode.status").read_text(encoding="utf-8")
        except OSError:
            continue
        if "command=release" in text:
            return text.strip()
    raise RuntimeError("takeover release not confirmed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", nargs=2, type=int, required=True)
    ap.add_argument("--include-builders", action="store_true")
    ap.add_argument("--release", action="store_true", help="release ai takeover first")
    ap.add_argument("--port", type=int, default=41234)
    args = ap.parse_args()

    from bridge.rts.game_link import GameLink

    link = GameLink(port=args.port)
    with Pilot(link=link) as pilot:
        info = pilot.describe()
        print(json.dumps(info, ensure_ascii=False), flush=True)
        if args.release:
            print("release:", release_takeover(), flush=True)
        units = [u for u in pilot.units() if u.domain != "build" or args.include_builders]
        ids = [u.unit_id for u in units]
        if not ids:
            raise SystemExit("no mobile units to move")
        pilot.delegate(ids)
        receipt = pilot.move(ids, args.target[0], args.target[1])
        print(f"move done: {len(ids)} units -> {tuple(args.target)} "
              f"({receipt.stage.value}, accepted={receipt.accepted_count})", flush=True)


if __name__ == "__main__":
    main()
