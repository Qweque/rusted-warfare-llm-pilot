"""Read Rusted Warfare ``.replay`` command logs into per-player timelines.

A replay file is::

    \\x00\\x13rustedWarfareReplay  <header>  "gamesave" <zlib save> <SAVE END>
    <block>* "end" "endReplayMetaData" {frames:...}

After ``<SAVE END>`` the remaining stream is a sequence of blocks::

    writeUTF(name)  writeInt(length)  length bytes of payload

The blocks we care about are ``rc`` (one command per block) and ``chat``.
Inside ``rc``::

    int32 frame ; UTF "c" ; int32 length ; command payload

The command payload is ``com.corrodinggames.rts.gameFramework.e.a(as)``
(read back by ``e.a(k)``).  The first byte is the **team/player id** (the game
calls it ``team``; the parser is explicit about it because the field is the
only player attribution in the stream).  Then, in order:

* bool has ``order`` (``units.au`` production order): enum, unit type,
  world x/y, unit reference, byte, two floats, three bools, optional action;
* bool ``e``, bool ``g``;
* int action index, int enum;
* bool has point ``z`` (world x/y);
* bool ``o``;
* int count, that many int64 selected unit ids;
* bool has team reference (byte);
* bool has point ``l`` (world x/y);
* int64 target unit id;
* UTF action id (``"-1"`` when the click has no named action);
* bool ``f``, int16 ``q``, bool ``r`` (+ byte/2 floats/int when true);
* int sub-command count (each a compressed ``d`` blob, not decoded here);
* bool ``h``.

Frame numbers are game ticks at 30 ticks/s.

The output is intentionally plain data: ``(frame, team, action, order, units)``
so the same records can feed offline analysis (``tools/study_replays.py``) and
behaviour cloning without importing the simulator.
"""

from __future__ import annotations

import struct
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

TICKS_PER_SECOND = 30
MAGIC = b"rustedWarfareReplay"
SAVE_END = b"<SAVE END>"


@dataclass(frozen=True)
class Command:
    """One click/order decoded from a replay."""

    frame: int
    team: int
    action: str | None = None       # named action id, None for movement clicks
    order_type: str | None = None   # building/production order carried in the click
    order_x: float | None = None    # world units
    order_y: float | None = None
    target_x: float | None = None
    target_y: float | None = None
    units: tuple[int, ...] = ()     # selected unit ids
    sub_commands: int = 0

    @property
    def game_s(self) -> float:
        return self.frame / TICKS_PER_SECOND

    @property
    def kind(self) -> str:
        """``build`` / ``train`` / ``upgrade`` / ``move`` / ``other``."""
        if self.order_type:
            return "build"
        if self.action is None:
            return "move"
        low = self.action.lower()
        if low.startswith("u_"):
            return "train"
        if low.startswith("b_"):
            return "build"
        if "extractor" in low or "factory" in low or "turret" in low:
            return "upgrade"
        return "other"


@dataclass
class Replay:
    path: str
    frames: int = 0
    time_ms: int = 0
    metadata: dict = field(default_factory=dict)
    commands: list[Command] = field(default_factory=list)
    chats: list[dict] = field(default_factory=list)


# ------------------------------------------------------------------ container
def _read_utf(data: bytes, i: int) -> tuple[str, int]:
    if i + 2 > len(data):
        raise ValueError(f"truncated string length at {i}")
    size = struct.unpack(">H", data[i:i + 2])[0]
    end = i + 2 + size
    if end > len(data):
        raise ValueError(f"truncated string body at {i} (size {size})")
    return data[i + 2:end].decode("utf-8", "replace"), end


def iter_blocks(data: bytes, start: int):
    """Yield ``(name, payload)`` for the post-save block stream."""
    i = start
    while i < len(data):
        name, i = _read_utf(data, i)
        if i + 4 > len(data):
            return
        size = struct.unpack(">I", data[i:i + 4])[0]
        i += 4
        yield name, data[i:i + size]
        i += size


class _Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.i = 0

    def remaining(self) -> int:
        return len(self.data) - self.i

    def byte(self) -> int:
        value = self.data[self.i]
        self.i += 1
        return value

    def boolean(self) -> bool:
        return self.byte() != 0

    def int32(self) -> int:
        value = struct.unpack(">i", self.data[self.i:self.i + 4])[0]
        self.i += 4
        return value

    def int16(self) -> int:
        value = struct.unpack(">h", self.data[self.i:self.i + 2])[0]
        self.i += 2
        return value

    def int64(self) -> int:
        value = struct.unpack(">q", self.data[self.i:self.i + 8])[0]
        self.i += 8
        return value

    def float32(self) -> float:
        value = struct.unpack(">f", self.data[self.i:self.i + 4])[0]
        self.i += 4
        return value

    def utf(self) -> str:
        value, self.i = _read_utf(self.data, self.i)
        return value

    def optional_utf(self) -> str | None:
        return self.utf() if self.boolean() else None

    def unit_type(self) -> str | None:
        """Unit type reference: -1 null, -2 custom name, else ordinal id."""
        tag = self.int32()
        if tag == -2:
            return self.utf()
        if tag == -1:
            return None
        return f"unit#{tag}"


def decode_command(payload: bytes) -> Command:
    """Decode the inner ``c`` payload of one ``rc`` block."""
    r = _Reader(payload)
    team = r.byte()
    order_type = order_x = order_y = None
    if r.boolean():
        # units.au: production order carried by the click (e.g. "extractorT1").
        r.int32()                       # order kind enum
        order_type = r.unit_type()
        order_x = r.float32()
        order_y = r.float32()
        r.int64()                       # order unit reference
        r.byte()                        # flags
        r.float32()                     # k
        r.float32()                     # l
        r.boolean()                     # m
        r.boolean()                     # j
        r.boolean()                     # n
        r.optional_utf()                # order action id
    r.boolean()                         # e
    r.boolean()                         # g
    r.int32()                           # action index
    r.int32()                           # enum
    target_x = target_y = None
    if r.boolean():
        target_x = r.float32()
        target_y = r.float32()
    r.boolean()                         # o
    count = r.int32()
    units = tuple(r.int64() for _ in range(count))
    if r.boolean():                     # team reference
        r.byte()
    if r.boolean():
        r.float32()                     # l point
        r.float32()
    r.int64()                           # target unit id
    action = r.utf()
    if action == "-1":
        action = None
    r.boolean()                         # f
    r.int16()                           # q
    if r.boolean():                     # r
        r.byte()
        r.float32()
        r.float32()
        r.int32()
    sub_commands = r.int32()
    # The sub-command blobs (compressed d records) are not decoded; callers
    # only need the count to tell a single-target click from a group order.
    return Command(
        frame=0,
        team=team,
        action=action,
        order_type=order_type,
        order_x=order_x,
        order_y=order_y,
        target_x=target_x,
        target_y=target_y,
        units=units,
        sub_commands=sub_commands,
    )


def _decode_chat(payload: bytes) -> dict:
    r = _Reader(payload)
    frame = r.int32()
    r.int32()                           # -1
    speaker = r.utf() if r.boolean() else None
    text = r.utf() if r.boolean() else None
    return {"frame": frame, "speaker": speaker, "text": text}


def _decode_metadata(payload: bytes) -> dict:
    # Layout varies with version; the tail always carries a plain-text map
    # such as "{frames:53427,time:1762904,commandCount:8015,resyncCount:1}".
    text = payload.decode("latin-1", "replace")
    left, right = text.find("{"), text.rfind("}")
    if left < 0 or right <= left:
        return {}
    out: dict[str, int] = {}
    for part in text[left + 1:right].split(","):
        key, _, value = part.partition(":")
        try:
            out[key.strip()] = int(value)
        except ValueError:
            continue
    return out


def parse_replay(path: str | Path) -> Replay:
    data = Path(path).read_bytes()
    start = data.find(SAVE_END)
    if start < 0:
        raise ValueError(f"not a Rusted Warfare replay: {path}")
    start += len(SAVE_END)
    replay = Replay(path=str(path))
    for name, payload in iter_blocks(data, start):
        if name == "rc":
            if len(payload) < 6:
                continue
            frame = struct.unpack(">I", payload[:4])[0]
            _, i = _read_utf(payload, 4)
            size = struct.unpack(">I", payload[i:i + 4])[0]
            body = payload[i + 4:i + 4 + size]
            try:
                command = decode_command(body)
            except (IndexError, ValueError, struct.error):
                # A malformed tail must not lose the rest of the match.
                continue
            replay.commands.append(
                Command(**{**command.__dict__, "frame": frame}))
        elif name == "chat":
            try:
                replay.chats.append(_decode_chat(payload))
            except (IndexError, ValueError):
                continue
        elif name == "endReplayMetaData":
            replay.metadata = _decode_metadata(payload)
    replay.frames = int(replay.metadata.get("frames", 0))
    replay.time_ms = int(replay.metadata.get("time", 0))
    return replay


# ------------------------------------------------------------------ analysis
def _bucket(frame: int, size_s: int = 300) -> int:
    return frame // (TICKS_PER_SECOND * size_s)


def team_summaries(replay: Replay, bucket_s: int = 300) -> dict[int, dict]:
    """Per-team counts, openings and production phases."""
    out: dict[int, dict] = {}
    for command in replay.commands:
        team = out.setdefault(command.team, {
            "commands": 0, "first_frame": command.frame,
            "last_frame": command.frame,
            "builds": Counter(), "trains": Counter(),
            "upgrades": Counter(), "moves": 0,
            "first": {}, "buckets": defaultdict(Counter),
            "units_seen": set(), "build_sites": [],
        })
        team["commands"] += 1
        team["first_frame"] = min(team["first_frame"], command.frame)
        team["last_frame"] = max(team["last_frame"], command.frame)
        team["units_seen"].update(command.units)
        bucket = team["buckets"][_bucket(command.frame)]
        kind = command.kind
        if kind == "build":
            team["builds"][command.order_type] += 1
            bucket["build"] += 1
            team["build_sites"].append(
                (round(command.order_x / 20.0), round(command.order_y / 20.0))
                if command.order_x is not None else None)
            team["first"].setdefault(command.order_type, command.frame)
        elif kind == "train":
            team["trains"][command.action] += 1
            bucket["train"] += 1
            team["first"].setdefault(command.action, command.frame)
        elif kind == "upgrade":
            team["upgrades"][command.action] += 1
            bucket["upgrade"] += 1
            team["first"].setdefault(command.action, command.frame)
        elif kind == "move":
            team["moves"] += 1
            bucket["move"] += 1
        else:
            bucket["other"] += 1
    for team in out.values():
        team["units_seen"] = len(team["units_seen"])
        team["buckets"] = {k: dict(v) for k, v in sorted(team["buckets"].items())}
    return out


def economy_score(team: dict) -> int:
    """Upgrade count weighted like income: T2 +1, T3 +2."""
    score = 0
    for action, count in team["upgrades"].items():
        low = action.lower()
        if "extractor" not in low:
            continue
        if "t3" in low:
            score += 2 * count
        elif "t2" in low:
            score += count
    return score


def ranking(replay: Replay) -> list[tuple[int, dict]]:
    """Most likely winners first: economy upgrades, then production, activity."""
    summaries = team_summaries(replay)
    rows = []
    for team_id, team in summaries.items():
        late = sum(
            sum(counter.values())
            for bucket, counter in team["buckets"].items()
            if bucket >= max(0, _bucket(team["last_frame"]) - 1))
        rows.append((team_id, {
            "economy": economy_score(team),
            "trains": sum(team["trains"].values()),
            "commands": team["commands"],
            "late_actions": late,
        }))
    rows.sort(
        key=lambda item: (item[1]["economy"], item[1]["trains"],
                          item[1]["commands"]),
        reverse=True)
    return rows


def format_seconds(frame: int) -> str:
    seconds = frame // TICKS_PER_SECOND
    return f"{seconds // 60}:{seconds % 60:02d}"
