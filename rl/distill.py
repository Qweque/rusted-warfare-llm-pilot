"""Distil the LLM commander (teacher) into a fast local policy (student).

The teacher is slow (one directive every ~17 s on the only reachable model),
so it cannot sit in the 0.5 s loop.  While the teacher plays, the runner logs
the exact policy input (24 scalars + 5x8x8 grid) and the macro action derived
from the teacher's directive.  This module trains the same ``ActorCritic`` on
those pairs, and the resulting checkpoint runs at well under a millisecond.

Usage:
    python -m rl.distill --logs "rl/runs/*-bot/session-*.jsonl" \
        --out rl/runs/distilled --init rl/runs/ai_bc/pretrained.pt
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import torch

from .ppo import ActorCritic
from .real_bc import benchmark, train_stage

SCALARS = 24
GRID = 8


def load_teacher_records(paths):
    """All decision records that carry ``features`` (commander runs)."""
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                features = row.get("features")
                if not isinstance(features, dict):
                    continue
                if "econ" not in row or "army" not in row:
                    continue
                rows.append(row)
    return rows


def build_dataset(rows):
    if not rows:
        return None
    scalars, grids, econ, army = [], [], [], []
    for row in rows:
        feats = row["features"]
        scalar = np.asarray(feats.get("scalars"), dtype=np.float32)
        grid = np.asarray(feats.get("grid"), dtype=np.float32)
        if scalar.shape != (SCALARS,) or grid.shape != (5, GRID, GRID):
            continue
        scalars.append(scalar)
        grids.append(grid)
        econ.append(int(row["econ"]))
        army.append(int(row["army"]))
    if not scalars:
        return None
    return {
        "scalars": np.stack(scalars),
        "grid": np.stack(grids),
        "econ": np.asarray(econ, dtype=np.int64),
        "army": np.asarray(army, dtype=np.int64),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs", default="rl/runs/*-bot/session-*.jsonl")
    ap.add_argument("--out", default="rl/runs/distilled")
    ap.add_argument("--init", default=None,
                    help="optional checkpoint to start from (e.g. ai_bc)")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    paths = sorted(glob.glob(args.logs))
    rows = load_teacher_records(paths)
    data = build_dataset(rows)
    if data is None:
        raise SystemExit("no teacher records with features yet "
                         "(run a match with --commander llm)")
    print(f"{len(paths)} log files, {len(data['econ'])} teacher samples",
          flush=True)

    net = ActorCritic().to(torch.device(args.device))
    if args.init:
        checkpoint = torch.load(args.init, map_location="cpu")
        state = checkpoint.get("model", checkpoint)
        net.load_state_dict(state)
        print(f"initialised from {args.init}", flush=True)
    train_stage(net, data, args.epochs, device=args.device, tag="distill")

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "policy.pt")
    torch.save({"model": net.state_dict(), "iter": 0}, path)
    perf = benchmark(net, args.device)
    print(f"saved {path}", flush=True)
    print(f"latency: mean {perf['mean_ms']:.2f}ms "
          f"p95 {perf['p95_ms']:.2f}ms -> {perf['decisions_per_s']:.0f}/s",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
