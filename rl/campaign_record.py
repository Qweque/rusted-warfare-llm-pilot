"""Record real campaign battles from the game agent into JSONL.

The agent listens on 127.0.0.1:41234 and streams NDJSON: a hello line, then
``map`` and ``snapshot`` events.  This script keeps a single connection and
appends every line to a session file so campaign games can later be used as
training data.  It never sends commands.

Usage:
    python -m rl.campaign_record --out rl/runs/campaign
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import time


def connect(port: int):
    sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    sock.settimeout(None)
    return sock


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=41234)
    ap.add_argument("--out", default="rl/runs/campaign")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(args.out, f"session-{stamp}.jsonl")
    print(f"recording to {path}", flush=True)

    while True:
        try:
            sock = connect(args.port)
        except OSError:
            time.sleep(2.0)
            continue
        print(f"connected on port {args.port}", flush=True)
        try:
            with sock, open(path, "a", encoding="utf-8") as out:
                reader = sock.makefile("r", encoding="utf-8")
                for line in reader:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    kind = msg.get("type")
                    if kind == "hello":
                        print(f"hello protocol={msg.get('protocol')}", flush=True)
                    out.write(line + "\n")
                    out.flush()
        except OSError:
            pass
        time.sleep(2.0)


if __name__ == "__main__":
    main()
