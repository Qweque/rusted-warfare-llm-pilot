"""Behaviour cloning from recorded real battles (campaign + multiplayer).

The recorder (``rl/campaign_record.py``) stores every agent snapshot as JSONL:
per-second unit/building lists for the local player, visible enemies, map and
the ``current_order`` / ``production_queue`` each unit carries.  This module
turns those recordings into the simulator's macro observations (24 scalars +
5x8x8 grid) and derives the macro action the players actually took, so the
policy can be seeded from real behaviour instead of only from the
reconstructed ``BuiltinAIReference``.

Two sources are supported:

* ``local``  - the recorded player's own units (campaign run: the built-in AI
  playing mission 1);
* ``enemy``  - the visible opposing units (the multiplayer match: the real
  human opponent).  Only what was visible is used; fog is a known gap.

This is a macro-behaviour prior, not a mouse/keyboard policy: the recordings
contain unit orders, not input events.  The point is to give PPO a realistic
starting point (build order, expansion timing, when armies move) before the
separate screen-to-input layer exists.

Usage:
    python -m rl.real_bc --out rl/runs/real_bc
    python -m rl.train --resume rl/runs/real_bc/pretrained.pt --out rl/runs/ppo_real
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import unit_stats
from .ppo import ActorCritic

GRID = 8
MAX_TIME = 600.0
DECISION_DT = 2.0

# Observation layout.  The first 24 scalars and the first 5 grid planes are the
# original simulator observation; everything after them is real-game
# information (weapon reach, air, health, income, distance) that the simulator
# never modelled.  ``ActorCritic`` is built with the actual sizes, so old
# checkpoints keep working.
SCALARS = 54
GRID_PLANES = 7
_BASE_SCALARS = 24
_BASE_PLANES = 5

# Credits per second from one extractor at each tier (game ini: +8/+12/+20)
# and from one resource fabricator (+2/+7/+14).  Fabricators do not need a
# resource pool, which is why the action space now offers them explicitly.
_INCOME_PER_TIER = {1: 8.0, 2: 12.0, 3: 20.0}
_FABRICATOR_INCOME_PER_TIER = {1: 2.0, 2: 7.0, 3: 14.0}


ECON_NAMES = ["none", "extractor", "factory", "turret",
              "up_extractor", "up_factory", "up_turret", "air_factory",
              "mech_factory", "repair_bay", "fabricator", "command_center",
              "outpost", "aa_turret", "laser_defence", "experimental_factory",
              "up_fabricator"]
ARMY_NAMES = ["none", "tank", "artillery", "attack", "defend"]
# Production head: 0-6 keep the original semantics so old checkpoints stay
# meaningful; 7+ are the T2/T3 hulls the built-in AI actually fields.
PRODUCE_NAMES = ["none", "tank", "artillery", "reserved_3", "reserved_4",
                 "air_mix", "scout", "heavy_tank", "laser_tank",
                 "mammoth_tank", "mech", "experimental"]


# --------------------------------------------------------------------- types
def _tier(low: str) -> int:
    if "t3" in low:
        return 3
    return 2 if "t2" in low else 1


def classify_building(kind: str):
    """Map a Rusted Warfare building type to (sim_kind, tier) or None."""
    low = kind.lower()
    if "extractor" in low:
        if "t3" in low or "overclocked" in low or "reinforced" in low:
            return "extractor", 3
        if "t2" in low:
            return "extractor", 2
        return "extractor", 1
    if "fabricator" in low:
        if "t3" in low:
            return "fabricator", 3
        if "t2" in low:
            return "fabricator", 2
        return "fabricator", 1
    if "commandcenter" in low:
        return "commandcenter", 1
    if "outpost" in low:
        return "outpost", 2 if "t2" in low else 1
    if "experimentallandfactory" in low:
        return "experimental", 1
    if "seafactory" in low:
        return "seafactory", 2 if "t2" in low else 1
    if "factory" in low:
        return "factory", _tier(low)
    if "turret" in low or "defence" in low:
        return "turret", _tier(low)
    return None


# Air hulls seen in real replays.  The simulator has no air, so these are only
# counted (never produced by the learned policy); the scripted macro uses the
# "air" class when an airFactory exists.
_AIR_WORDS = ("helicopter", "interceptor", "gunship", "airship", "bomber",
              "dropship", "jet", "firebee")


def classify_unit(kind: str):
    low = kind.lower()
    if "builder" in low or "fabricator" in low or "engineer" in low:
        return "builder"
    if "scout" in low or "spy" in low:
        return "scout"
    if "artillery" in low:
        return "artillery"
    if "tank" in low:
        return "tank"
    if any(word in low for word in _AIR_WORDS):
        return "air"
    return None


# ------------------------------------------------------------------ loading
_SNAP_UNIT_KEYS = ("id", "type", "x", "y", "hp", "max_hp", "building",
                   "domain", "movement", "production_queue", "current_order",
                   "action")


def _slim_snapshot(msg):
    """Keep only what featurize/label_step read; recordings carry per-unit
    action tables that made a 1 GB file cost several GB of RAM."""
    snap = {key: msg[key] for key in ("match_id", "seq", "game_s", "game_ms")
            if key in msg}
    team = msg.get("team")
    if isinstance(team, dict):
        snap["team"] = {key: team[key] for key in ("id", "funds") if key in team}
    for key in ("own", "allies", "visible_enemies"):
        units = msg.get(key)
        if units is not None:
            snap[key] = [{k: unit[k] for k in _SNAP_UNIT_KEYS if k in unit}
                         for unit in units]
    return snap


def load_sessions(paths):
    """Return [{map, snaps}] for every recorded session, snaps sorted by time."""
    sessions = []
    for path in paths:
        map_info = None
        snaps = []
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if msg.get("type") == "map":
                    map_info = msg
                elif msg.get("type") == "snapshot":
                    snaps.append(_slim_snapshot(msg))
        if not map_info:
            continue
        # A recording file can hold more than one match (a loop started with
        # ``--matches N`` reuses the same file).  Split per ``match_id`` so
        # each match keeps its own timeline; a match with a single snapshot is
        # the stale tail of the previous one and is dropped.
        by_match = {}
        for snap in snaps:
            by_match.setdefault(snap.get("match_id"), []).append(snap)
        for match_id, group in by_match.items():
            if len(group) < 2:
                continue
            group.sort(key=lambda s: (s.get("game_ms", 0), s.get("seq", 0)))
            sessions.append({"path": path, "map": map_info, "snaps": group,
                             "match_id": match_id})
    return sessions


def _sides(snap, side):
    if side == "local":
        return snap.get("own", []), snap.get("visible_enemies", [])
    # enemy perspective: the recorded opponents are "mine", everyone else
    # visible to the recorder is opposition.
    mine = snap.get("visible_enemies", [])
    theirs = list(snap.get("own", [])) + list(snap.get("allies", []))
    return mine, theirs


# --------------------------------------------------------------- featurize
def _field(unit, name, default=None):
    """Field access that works on recording dicts and ``UnitObservation``."""
    if isinstance(unit, dict):
        return unit.get(name, default)
    return getattr(unit, name, default)


def _point(unit):
    if isinstance(unit, dict):
        return float(unit.get("x", 0.0) or 0.0), float(unit.get("y", 0.0) or 0.0)
    point = getattr(unit, "point", None)
    if point is None:
        return 0.0, 0.0
    return float(getattr(point, "x", 0.0)), float(getattr(point, "y", 0.0))


def _is_air_unit(unit):
    domain = str(_field(unit, "domain", "") or "").lower()
    movement = str(_field(unit, "movement", "") or "").upper()
    return (domain == "air" or movement == "AIR"
            or unit_stats.is_air(_field(unit, "type", "")))


def _counts(units):
    """Aggregate one side's units (dict snapshots or observations)."""
    c = {"builder": 0, "extractor": 0, "extractor2": 0, "extractor3": 0,
         "factory": 0, "factory2": 0, "turret": 0, "turret2": 0,
         "tank": 0, "artillery": 0, "scout": 0, "air": 0,
         "mobile": 0, "aa": 0, "hp": 0.0, "hp_max": 0.0,
         "queue": 0, "idle_builders": 0, "income": 0.0,
         "fabricator": 0, "fabricator_income": 0.0, "commandcenter": 0,
         "outpost": 0, "aa_turret": 0, "laserdefence": 0,
         "experimental_factory": 0, "seafactory": 0, "repairbay": 0}
    for unit in units or ():
        building = bool(_field(unit, "building", False))
        kind_name = str(_field(unit, "type", "") or "")
        c["hp"] += max(0.0, float(_field(unit, "hp", 0.0) or 0.0))
        c["hp_max"] += max(0.0, float(_field(unit, "max_hp", 0.0) or 0.0))
        if building:
            low_name = kind_name.lower()
            # Named economy/utility structures are counted separately from the
            # turret buckets so the policy can see what the base is spending on.
            if "repairbay" in low_name or "repair_bay" in low_name:
                c["repairbay"] += 1
            if "antiair" in low_name:
                c["aa_turret"] += 1
            if "laserdefence" in low_name or "laser_defence" in low_name:
                c["laserdefence"] += 1
            if "experimentallandfactory" in low_name:
                c["experimental_factory"] += 1
            if "seafactory" in low_name:
                c["seafactory"] += 1
            kind = classify_building(kind_name)
            if kind is None:
                continue
            base, tier = kind
            if base == "extractor":
                c["extractor" if tier == 1 else
                  "extractor2" if tier == 2 else "extractor3"] += 1
                c["income"] += _INCOME_PER_TIER.get(tier, 8.0)
            elif base == "fabricator":
                c["fabricator"] += 1
                gain = _FABRICATOR_INCOME_PER_TIER.get(tier, 2.0)
                c["fabricator_income"] += gain
                c["income"] += gain
            elif base == "commandcenter":
                c["commandcenter"] += 1
            elif base == "outpost":
                c["outpost"] += 1
            elif base == "turret":
                c["turret" if tier == 1 else "turret2"] += 1
            elif base in ("experimental", "seafactory"):
                pass  # counted by name above; neither is a turret
            elif base == "factory":
                c["factory" if tier == 1 else "factory2"] += 1
            else:
                c["turret" if tier == 1 else "turret2"] += 1
            c["queue"] += len(_field(unit, "production_queue", ()) or ())
        else:
            kind = classify_unit(kind_name)
            air_unit = _is_air_unit(unit)
            # ``air`` is its own bucket: ``classify_unit`` already returns
            # "air" for these, so counting both would double them.
            if kind and kind != "air":
                c[kind] += 1
            if air_unit or kind == "air":
                c["air"] += 1
            if kind != "builder" and str(_field(unit, "domain", "")).lower() != "build":
                c["mobile"] += 1
            if unit_stats.can_attack_air(kind_name):
                c["aa"] += 1
            if kind == "builder" or str(_field(unit, "domain", "")).lower() == "build":
                order = _field(unit, "current_order", None)
                action = str(_field(unit, "action", "") or "").lower()
                if not order and action in ("", "idle", "none"):
                    c["idle_builders"] += 1
    return c


def count_units(own, enemies):
    """``(mine, theirs)`` count dicts; used for the runner's enemy memory."""
    return _counts(own), _counts(enemies)


def _split_units(own, enemies):
    """Mobile combat units, and every enemy, with positions."""
    own_mobile, enemy_all = [], []
    for unit in own or ():
        if bool(_field(unit, "building", False)):
            continue
        if str(_field(unit, "domain", "")).lower() == "build":
            continue
        if classify_unit(str(_field(unit, "type", "") or "")) == "builder":
            continue
        own_mobile.append(unit)
    for unit in enemies or ():
        enemy_all.append(unit)
    return own_mobile, enemy_all


def _reach(unit):
    kind = str(_field(unit, "type", "") or "")
    movement = _field(unit, "movement", None) or _field(unit, "domain", None)
    return unit_stats.reach_cells(unit_stats.attack_range(kind, movement))


def _nearest(points, point):
    if not points or point is None:
        return None
    px, py = point
    return min(((px - x) ** 2 + (py - y) ** 2) ** 0.5 for x, y in points)


def featurize(map_info, snap, side="local", enemy_counts=None):
    """Policy input for one snapshot.

    Layout: 53 scalars and a 7x8x8 grid.  The first 24 scalars and first 5
    planes are the simulator's original observation; the rest are real-game
    information the simulator does not model (weapon reach per hull, air
    composition, health, income, distance to the enemy, and the economy
    structures the extended action space can build).  ``enemy_counts``
    lets the live runner substitute its decayed memory of an unseen enemy for
    the fog-limited counts.
    """
    width = float(map_info.get("width") or 1)
    height = float(map_info.get("height") or 1)
    own, enemies = _sides(snap, side)

    mine = _counts(own)
    theirs = enemy_counts if enemy_counts is not None else _counts(enemies)
    own_mobile, _ = _split_units(own, enemies)
    enemy_mobile = [u for u in enemies or ()
                    if not bool(_field(u, "building", False))]

    funds = float((snap.get("team") or {}).get("funds", 0.0))
    game_s = float(snap.get("game_s", 0))
    max_dim = max(width, height, 1.0)
    own_base_point, enemy_base_point = _base_positions(own, enemies)

    own_points = [_point(unit) for unit in own_mobile]
    enemy_points = [_point(unit) for unit in enemies or ()]
    centroid = None
    if own_points:
        centroid = (sum(p[0] for p in own_points) / len(own_points),
                    sum(p[1] for p in own_points) / len(own_points))

    def norm_distance(value):
        return 1.0 if value is None else min(1.0, float(value) / max_dim)

    nearest_enemy = _nearest(enemy_points, own_base_point)
    centroid_home = _nearest([centroid], own_base_point) if centroid else None
    centroid_enemy = _nearest([centroid], enemy_base_point) if centroid else None

    # Range-aware fractions: "can my units shoot something right now" and
    # "is something shooting at them".  Both use each unit's own weapon reach
    # against the distance to the nearest *visible* enemy.
    in_range = threatened = 0
    enemy_reach = [(point, _reach(unit))
                   for unit, point in zip(enemy_mobile,
                                          [_point(u) for u in enemy_mobile])]
    for unit in own_mobile:
        point = _point(unit)
        reach = _reach(unit)
        if reach > 0.0 and any(
                ((point[0] - ex) ** 2 + (point[1] - ey) ** 2) ** 0.5 <= reach
                for ex, ey in enemy_points):
            in_range += 1
        if any(reach_E > 0.0 and
               ((point[0] - ex) ** 2 + (point[1] - ey) ** 2) ** 0.5 <= reach_E
               for (ex, ey), reach_E in enemy_reach):
            threatened += 1
    own_units = max(1, len(own_mobile))

    turret_range = 0.0
    for unit in own or ():
        if not bool(_field(unit, "building", False)):
            continue
        kind_name = str(_field(unit, "type", "") or "").lower()
        if "turret" in kind_name or "defence" in kind_name:
            turret_range = max(turret_range, unit_stats.attack_range(kind_name))
    turret_reach = unit_stats.reach_cells(turret_range)
    under_turrets = 0
    if own_base_point is not None and turret_reach > 0.0:
        under_turrets = sum(
            1 for x, y in enemy_points
            if ((x - own_base_point[0]) ** 2
                + (y - own_base_point[1]) ** 2) ** 0.5 <= turret_reach)
    near_base = 0
    if own_base_point is not None:
        near_base = sum(
            1 for x, y in enemy_points
            if ((x - own_base_point[0]) ** 2
                + (y - own_base_point[1]) ** 2) ** 0.5 <= 25.0)

    own_reach = unit_stats.max_range(own_mobile)
    enemy_max_reach = unit_stats.max_range(enemy_mobile)

    scalars = np.array([
        # --- simulator layout (indices 0-23) -----------------------------
        funds / 2000.0,
        min(1.0, game_s / MAX_TIME),
        mine["builder"] / 4.0,
        mine["extractor"] / 6.0,
        mine["extractor2"] / 4.0,
        mine["extractor3"] / 4.0,
        mine["factory"] / 3.0,
        mine["factory2"] / 2.0,
        mine["turret"] / 8.0,
        mine["turret2"] / 4.0,
        theirs["builder"] / 4.0,
        theirs["extractor"] / 6.0,
        theirs["extractor2"] / 4.0,
        theirs["extractor3"] / 4.0,
        theirs["factory"] / 3.0,
        theirs["factory2"] / 2.0,
        theirs["turret"] / 8.0,
        theirs["turret2"] / 4.0,
        mine["tank"] / 25.0,
        mine["artillery"] / 10.0,
        theirs["tank"] / 25.0,
        theirs["artillery"] / 10.0,
        0.0,
        0.0,
        # --- real-game extras (indices 24-44) ----------------------------
        mine["mobile"] / 25.0,
        theirs["mobile"] / 25.0,
        mine["air"] / 6.0,
        theirs["air"] / 6.0,
        mine["aa"] / 6.0,
        theirs["aa"] / 6.0,
        (mine["hp"] / mine["hp_max"]) if mine["hp_max"] > 0 else 0.0,
        (theirs["hp"] / theirs["hp_max"]) if theirs["hp_max"] > 0 else 0.0,
        norm_distance(nearest_enemy),
        norm_distance(centroid_home),
        norm_distance(centroid_enemy),
        in_range / own_units,
        threatened / own_units,
        under_turrets / 10.0,
        mine["queue"] / 10.0,
        mine["idle_builders"] / 4.0,
        mine["income"] / 40.0,
        near_base / 10.0,
        min(1.0, own_reach / 300.0),
        min(1.0, enemy_max_reach / 300.0),
        max(-1.0, min(1.0, (own_reach - enemy_max_reach) / 300.0)),
        # --- economy/utility structures (indices 45-52) ------------------
        mine["fabricator"] / 4.0,
        mine["commandcenter"] / 2.0,
        mine["outpost"] / 2.0,
        mine["aa_turret"] / 4.0,
        mine["laserdefence"] / 2.0,
        mine["experimental_factory"] / 1.0,
        mine["seafactory"] / 1.0,
        mine["fabricator_income"] / 20.0,
        # --- repair bay (index 53) ---------------------------------------
        # A bay heals one unit at a time, so the count tells the policy
        # whether routing wounded hulls home is even possible.
        mine["repairbay"] / 2.0,
    ], dtype=np.float32)

    planes = np.zeros((GRID_PLANES, GRID, GRID), dtype=np.float32)
    cell_x, cell_y = width / GRID, height / GRID

    def add(plane, x, y, value):
        gx = min(GRID - 1, max(0, int(x / cell_x)))
        gy = min(GRID - 1, max(0, int(y / cell_y)))
        planes[plane, gy, gx] += value

    for u in own or ():
        x, y = _point(u)
        add(2 if bool(_field(u, "building", False)) else 0, x, y,
            2.0 if bool(_field(u, "building", False)) else 1.0)
    for u in enemies or ():
        x, y = _point(u)
        add(3 if bool(_field(u, "building", False)) else 1, x, y,
            2.0 if bool(_field(u, "building", False)) else 1.0)
    for point in map_info.get("resources", ()):
        add(4, float(point.get("x", 0)), float(point.get("y", 0)), 1.0)

    # Planes 5/6: which grid cells sit inside someone's weapon reach.  That is
    # what "the tank line is 6 cells away from the artillery" looks like to a
    # convolutional layer, which pure counts cannot express.
    def mark(plane, units):
        # A grid cell is 12+ cells wide on this map, so a 6.5-cell weapon
        # reach can miss every cell centre even when it covers half a cell.
        # Treat a cell as covered when the reach touches it, i.e. within
        # reach + half the cell diagonal of its centre.
        margin = 0.5 * (cell_x ** 2 + cell_y ** 2) ** 0.5
        for unit in units or ():
            reach = _reach(unit)
            if reach <= 0.0:
                continue
            x, y = _point(unit)
            span = reach + margin
            gx0 = max(0, int((x - span) / cell_x))
            gx1 = min(GRID - 1, int((x + span) / cell_x))
            gy0 = max(0, int((y - span) / cell_y))
            gy1 = min(GRID - 1, int((y + span) / cell_y))
            for gy in range(gy0, gy1 + 1):
                cy = (gy + 0.5) * cell_y
                for gx in range(gx0, gx1 + 1):
                    cx = (gx + 0.5) * cell_x
                    if (cx - x) ** 2 + (cy - y) ** 2 <= span * span:
                        planes[plane, gy, gx] += 1.0

    mark(5, enemy_mobile)
    mark(6, own_mobile)

    planes[0] = np.clip(planes[0] / 10.0, 0.0, 1.0)
    planes[1] = np.clip(planes[1] / 10.0, 0.0, 1.0)
    planes[2] = np.clip(planes[2] / 6.0, 0.0, 1.0)
    planes[3] = np.clip(planes[3] / 6.0, 0.0, 1.0)
    planes[5] = np.clip(planes[5] / 3.0, 0.0, 1.0)
    planes[6] = np.clip(planes[6] / 3.0, 0.0, 1.0)
    return {"scalars": scalars, "grid": planes}


# ----------------------------------------------------------------- labels
def _base_positions(own, enemies):
    def find(units, name):
        for u in units:
            if u.get("building") and name in u.get("type", ""):
                return float(u.get("x", 0)), float(u.get("y", 0))
        return None

    return find(own, "commandCenter"), find(enemies, "commandCenter")


def label_step(prev, cur, side="local"):
    """Macro action (econ, army) the recorded player took between snapshots."""
    own_p, enemy_p = _sides(prev, side)
    own_c, enemy_c = _sides(cur, side)
    prev_b = {u["id"]: (classify_building(u.get("type", "")))
              for u in own_p if u.get("building")}
    cur_b = {u["id"]: (classify_building(u.get("type", "")))
             for u in own_c if u.get("building")}

    events = []  # (econ_action, weight)
    for uid, kind in cur_b.items():
        if kind is None:
            continue
        base, tier = kind
        old = prev_b.get(uid)
        if old is None:
            events.append(({"extractor": 1, "factory": 2, "turret": 3}[base], 1.0))
        elif old is not None and tier > old[1]:
            events.append(({"extractor": 4, "factory": 5, "turret": 6}[base], 1.0))
    # prefer the rarer upgrade decisions; otherwise the most frequent build
    upgrades = [e for e, _ in events if e >= 4]
    builds = [e for e, _ in events if e < 4]
    if upgrades:
        econ = max(set(upgrades), key=upgrades.count)
    elif builds:
        econ = max(set(builds), key=builds.count)
    else:
        econ = 0

    # Production queues: only own-side entries carry reliable types.
    prev_q = set()
    for u in own_p:
        for item in u.get("production_queue") or ():
            prev_q.add((u.get("id"), item.get("action")))
    new_items = []
    for u in own_c:
        for item in u.get("production_queue") or ():
            key = (u.get("id"), item.get("action"))
            if key not in prev_q:
                new_items.append(item)
    train_kind = None
    for item in new_items:
        kind = classify_unit(item.get("unit_type", ""))
        if kind == "tank":
            train_kind = 1
            break
        if kind == "artillery":
            train_kind = 2
    if train_kind is not None:
        army = train_kind
    else:
        own_base, enemy_base = _base_positions(own_c, enemy_c)
        attack = defense = False
        for u in own_c:
            order = u.get("current_order") or {}
            kind = order.get("kind")
            if kind in ("attack_move", "attack"):
                attack = True
            elif kind == "move" and order.get("x") is not None:
                if own_base and enemy_base:
                    tx, ty = float(order["x"]), float(order["y"])
                    d_own = (tx - own_base[0]) ** 2 + (ty - own_base[1]) ** 2
                    d_enemy = (tx - enemy_base[0]) ** 2 + (ty - enemy_base[1]) ** 2
                    if d_enemy < d_own:
                        attack = True
                    else:
                        defense = True
                else:
                    defense = True
        army = 3 if attack else (4 if defense else 0)
    return int(econ), int(army)


def build_dataset(sessions, side, min_dt=1.0, max_dt=3.5):
    scalars, grids, econ, army = [], [], [], []
    for session in sessions:
        map_info = session["map"]
        snaps = session["snaps"]
        # Snapshots may arrive faster than the label horizon (a 200 ms stream
        # for a fast reaction loop).  Pair every snapshot with the first later
        # one that is old enough, instead of dropping the whole recording.
        index = 0
        while index < len(snaps):
            prev = snaps[index]
            cur = None
            for later in range(index + 1, len(snaps)):
                dt = (snaps[later].get("game_ms", 0) - prev.get("game_ms", 0)) / 1000.0
                if dt > max_dt:
                    break
                if dt >= min_dt:
                    cur = snaps[later]
                    break
            if cur is None:
                index += 1
                continue
            obs = featurize(map_info, prev, side)
            e, a = label_step(prev, cur, side)
            scalars.append(obs["scalars"])
            grids.append(obs["grid"])
            econ.append(e)
            army.append(a)
            index += 1
    if not scalars:
        return None
    return {
        "scalars": np.array(scalars, dtype=np.float32),
        "grid": np.array(grids, dtype=np.float32),
        "econ": np.array(econ, dtype=np.int64),
        "army": np.array(army, dtype=np.int64),
    }


# ------------------------------------------------------------------ train
def _class_weights(labels, n, power=1.0):
    """Inverse-frequency class weights, flattened by ``power``.

    Full inverse frequency (``power=1``) makes a rare label (air factory, 3% of
    the teacher's windows) four times heavier than the extractor label and the
    net answers it everywhere - early states included, where the teacher's own
    first move is an extractor.  ``power`` 0 disables the rebalancing and
    ``0.5`` keeps only the square-root of it.
    """
    counts = np.bincount(labels, minlength=n).astype(np.float64)
    weights = counts.sum() / (len(counts) * np.clip(counts, 1.0, None))
    if power != 1.0:
        weights = np.power(weights, float(power))
    return np.clip(weights, 0.05, 10.0)


def train_stage(net, data, epochs, batch=128, lr=3e-4, device="cpu", tag="stage",
                weight_power=1.0, val=None, eval_every=0, patience=0,
                baseline_score=None, select="joint"):
    device = torch.device(device)
    scalars = torch.as_tensor(data["scalars"], device=device)
    grids = torch.as_tensor(data["grid"], device=device)
    econ = torch.as_tensor(data["econ"], device=device)
    army = torch.as_tensor(data["army"], device=device)
    n = int(scalars.shape[0])
    n_econ = int(net.econ.out_features)
    n_army = int(net.army.out_features)
    w_e = torch.as_tensor(_class_weights(data["econ"], n_econ, weight_power),
                          dtype=torch.float32, device=device)
    w_a = torch.as_tensor(_class_weights(data["army"], n_army, weight_power),
                          dtype=torch.float32, device=device)
    # The production head only exists for real-game data; the simulator's two
    # actions keep the three-output network.
    use_produce = net.produce is not None and "produce" in data
    if use_produce:
        n_prod = int(net.produce.out_features)
        produce = torch.as_tensor(data["produce"], device=device)
        w_p = torch.as_tensor(_class_weights(data["produce"], n_prod,
                                             weight_power),
                              dtype=torch.float32, device=device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    print(f"{tag}: samples {n} econ {np.bincount(data['econ'], minlength=n_econ).tolist()} "
          f"army {np.bincount(data['army'], minlength=n_army).tolist()}", flush=True)
    if use_produce:
        print(f"{tag}: produce {np.bincount(data['produce'], minlength=n_prod).tolist()}",
              flush=True)
    best_state, best_epoch, best_score = None, None, None
    if baseline_score is not None:
        # A fine-tune must never end below the checkpoint it started from.
        best_score, best_epoch = float(baseline_score), 0
        best_state = copy.deepcopy(net.state_dict())
    stale = 0
    epochs_run = 0
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n, device=device)
        total = ce = ca = cp = 0
        for start in range(0, n, batch):
            idx = perm[start:start + batch]
            out = net(scalars[idx], grids[idx])
            logits_e, logits_a = out[0], out[1]
            loss = (F.cross_entropy(logits_e, econ[idx], weight=w_e)
                    + F.cross_entropy(logits_a, army[idx], weight=w_a))
            if use_produce:
                loss = loss + F.cross_entropy(out[2], produce[idx], weight=w_p)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += int(idx.numel())
            ce += int((logits_e.argmax(-1) == econ[idx]).sum())
            ca += int((logits_a.argmax(-1) == army[idx]).sum())
            if use_produce:
                cp += int((out[2].argmax(-1) == produce[idx]).sum())
        if epoch <= 3 or epoch % max(1, epochs // 5) == 0 or epoch == epochs:
            extra = f" produce acc {cp/total:.3f}" if use_produce else ""
            print(f"  {tag} epoch {epoch:3d} loss {loss.item():.4f} "
                  f"econ acc {ce/total:.3f} army acc {ca/total:.3f}{extra}",
                  flush=True)
        epochs_run = epoch
        if val is not None and eval_every > 0 and (
                epoch % eval_every == 0 or epoch == epochs):
            metrics = decision_metrics(net, val, device)
            score = metrics.get(select, metrics["joint"])
            print(f"  {tag} eval {epoch:3d} {select} {score:.3f} "
                  f"build {metrics['econ_rate_pred']:.3f}/"
                  f"{metrics['econ_rate_label']:.3f} "
                  f"f1 {metrics.get('build_f1', 0.0):.3f}", flush=True)
            if best_score is None or score > best_score + 1e-9:
                best_score = score
                best_epoch = epoch
                best_state = copy.deepcopy(net.state_dict())
                stale = 0
            else:
                stale += 1
            if patience > 0 and stale >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
        print(f"{tag}: kept epoch {best_epoch} {select} {best_score:.3f}",
              flush=True)
    return {"best_epoch": best_epoch, "best_score": best_score,
            "select": select, "epochs_run": epochs_run}


@torch.no_grad()
def decision_metrics(net, data, device="cpu") -> dict:
    """Held-out accuracies, the build rate, and joint head agreement."""
    device = torch.device(device)
    net.eval()
    scalars = torch.as_tensor(data["scalars"], device=device)
    grids = torch.as_tensor(data["grid"], device=device)
    use_produce = net.produce is not None and "produce" in data
    total = len(data["econ"])
    econ_ok = army_ok = prod_ok = joint = 0
    pred_build = label_build = build_tp = 0
    econ_pairs = []
    for start in range(0, total, 256):
        out = net(scalars[start:start + 256], grids[start:start + 256])
        pred_e = out[0].argmax(-1).cpu().numpy()
        pred_a = out[1].argmax(-1).cpu().numpy()
        target_e = data["econ"][start:start + 256]
        econ_pairs.append((pred_e, target_e))
        target_a = data["army"][start:start + 256]
        match_e = pred_e == target_e
        match_a = pred_a == target_a
        agree = match_e & match_a
        econ_ok += int(match_e.sum())
        army_ok += int(match_a.sum())
        pred_build += int((pred_e != 0).sum())
        label_build += int((target_e != 0).sum())
        build_tp += int(((pred_e != 0) & (target_e != 0)).sum())
        if use_produce:
            pred_p = out[2].argmax(-1).cpu().numpy()
            match_p = pred_p == data["produce"][start:start + 256]
            prod_ok += int(match_p.sum())
            agree = agree & match_p
        joint += int(agree.sum())
    net.train()
    n = max(1, total)
    precision = build_tp / max(1, pred_build)
    recall = build_tp / max(1, label_build)
    # Macro F1: every economy class the teacher used counts equally, so a
    # rare building the student never predicts is visible instead of being
    # drowned by the "do nothing" majority.
    pred_all = np.concatenate([pair[0] for pair in econ_pairs]) if econ_pairs else np.zeros(0)
    target_all = np.concatenate([pair[1] for pair in econ_pairs]) if econ_pairs else np.zeros(0)
    f1s = []
    for cls in np.unique(target_all):
        tp = int(((pred_all == cls) & (target_all == cls)).sum())
        fp = int(((pred_all == cls) & (target_all != cls)).sum())
        fn = int(((pred_all != cls) & (target_all == cls)).sum())
        f1s.append(2.0 * tp / max(1, 2 * tp + fp + fn))
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    metrics = {"n": int(total), "econ_acc": econ_ok / n,
               "army_acc": army_ok / n,
               "econ_rate_label": label_build / n,
               "econ_rate_pred": pred_build / n, "joint": joint / n,
               "build_precision": precision, "build_recall": recall,
               "econ_macro_f1": macro_f1,
               "build_f1": 2 * precision * recall
                           / max(1e-9, precision + recall)}
    if use_produce:
        metrics["produce_acc"] = prod_ok / n
    return metrics


def benchmark(net, device="cpu", runs=200):
    device = torch.device(device)
    # Sizes come from the net itself: teacher features are 45 scalars / 7
    # planes while the simulator still uses 24 / 5.
    n_scalars = int(net.scalar_fc[0].in_features)
    in_channels = int(net.conv[0].in_channels)
    scalars = torch.zeros(1, n_scalars, device=device)
    grid = torch.zeros(1, in_channels, GRID, GRID, device=device)
    with torch.no_grad():
        for _ in range(10):
            net(scalars, grid)
        times = []
        for _ in range(runs):
            start = time.perf_counter()
            net(scalars, grid)
            times.append((time.perf_counter() - start) * 1000.0)
    times.sort()
    params = sum(p.numel() for p in net.parameters())
    return {"params": params, "mean_ms": float(np.mean(times)),
            "p95_ms": float(times[int(len(times) * 0.95) - 1]),
            "decisions_per_s": 1000.0 / float(np.mean(times))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", default="rl/runs/campaign/session-20261128-205835.jsonl",
                    help="recording of the real human multiplayer match (enemy side)")
    ap.add_argument("--campaign", default="rl/runs/campaign/session-*.jsonl")
    ap.add_argument("--out", default="rl/runs/real_bc")
    ap.add_argument("--human-epochs", type=int, default=40)
    ap.add_argument("--campaign-epochs", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    human_sessions = load_sessions([p for p in [args.human] if os.path.exists(p)])
    campaign_paths = [p for p in glob.glob(args.campaign)
                      if os.path.abspath(p) != os.path.abspath(args.human)]
    campaign_sessions = load_sessions(campaign_paths)

    human = build_dataset(human_sessions, "enemy")
    campaign = build_dataset(campaign_sessions, "local")
    if human is None:
        raise SystemExit(f"no usable samples from human match: {args.human}")
    if campaign is None:
        raise SystemExit(f"no usable samples from campaign: {args.campaign}")

    net = ActorCritic(n_scalars=int(human["scalars"].shape[1]),
                      in_channels=int(human["grid"].shape[1])
                      ).to(torch.device(args.device))
    train_stage(net, human, args.human_epochs, device=args.device, tag="human")
    train_stage(net, campaign, args.campaign_epochs, device=args.device, tag="campaign",
                lr=2e-4)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "pretrained.pt")
    torch.save({"model": net.state_dict(), "iter": 0}, path)
    perf = benchmark(net, args.device)
    print(f"saved {path}", flush=True)
    print(f"latency: params {perf['params']:,} mean {perf['mean_ms']:.2f}ms "
          f"p95 {perf['p95_ms']:.2f}ms -> {perf['decisions_per_s']:.0f} decisions/s",
          flush=True)


if __name__ == "__main__":
    main()
