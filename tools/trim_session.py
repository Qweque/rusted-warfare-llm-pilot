"""把 100x 满编录制的 session 抽稀成训练可加载的副本。

录制每 33ms 一帧、一帧上千单位，单局 1~2GB；训练加载全部快照会吃掉
十几 GB 内存（实测 9GB 后被系统逼停）。只保留地图行和间隔
``--spacing`` 游戏秒的快照，写到 ``session-trim-*.jsonl``，训练时用
``--sessions "rl/runs/*/session-trim-*.jsonl"`` 指定。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def trim(src: Path, dst: Path, spacing: float) -> tuple[int, int]:
    kept = 0
    total = 0
    last_game_s: dict[str, float] = {}
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open(encoding="utf-8", errors="replace") as handle, \
            dst.open("w", encoding="utf-8") as out:
        for line in handle:
            total += 1
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = msg.get("type")
            if kind == "map":
                out.write(line if line.endswith("\n") else line + "\n")
                kept += 1
                continue
            if kind != "snapshot":
                continue
            match = str(msg.get("match_id") or "")
            try:
                game_s = float(msg.get("game_s") or 0.0)
            except (TypeError, ValueError):
                continue
            previous = last_game_s.get(match)
            if previous is not None and game_s - previous < spacing:
                continue
            last_game_s[match] = game_s
            out.write(line if line.endswith("\n") else line + "\n")
            kept += 1
    return kept, total


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="session-*.jsonl files")
    parser.add_argument("--spacing", type=float, default=120.0,
                        help="keep at most one snapshot per N game seconds")
    args = parser.parse_args(argv)
    for raw in args.paths:
        src = Path(raw)
        dst = src.with_name("session-trim-" + src.name.split("session-", 1)[-1])
        kept, total = trim(src, dst, args.spacing)
        print(f"{src.name}: kept {kept}/{total} lines -> {dst.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
