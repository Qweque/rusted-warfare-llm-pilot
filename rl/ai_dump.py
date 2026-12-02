"""Behaviour cloning from the *built-in AI*, recorded in real matches.

Unlike :mod:`rl.real_bc` (which reads the client's own recording), this module
uses ``ai-dump.jsonl``: the whole enemy team's map state, sampled every few
seconds by the campaign loop through the read-only ``dump <team>`` admin verb.
That is the teacher with fog removed — every building, every production queue
and every unit order of the AI that keeps beating us.

Labels are derived from what changed between two dumps (new building, tier-up,
new queue item, where units were ordered), reusing the same macro action space
as the policy: ``(econ 0-6, army 0-4)``.

Usage:
    python -m rl.ai_dump --dumps "rl/runs/*/ai-dump.jsonl" \
        --sessions "rl/runs/*/session-*.jsonl" --out rl/runs/ai_bc
"""

from __future__ import annotations

import argparse
import bisect
import glob
import json
import os
from fnmatch import fnmatch

import numpy as np
import torch

from .ppo import ActorCritic
from .real_bc import (ECON_NAMES, PRODUCE_NAMES, benchmark, classify_building,
                      classify_unit, decision_metrics, featurize, load_sessions,
                      train_stage)

MAX_PAIR_DT = 6.5
MIN_PAIR_DT = 4.0
# How far apart a dump and the client's own recording may be before the
# opponent units are left out of the teacher's observation.
OPPONENT_MATCH_S = 3.0


def expand_paths(spec):
    """Comma-separated glob patterns -> sorted unique matched paths."""
    paths = set()
    for part in str(spec).split(","):
        part = part.strip()
        if part:
            paths.update(glob.glob(part))
    return sorted(paths)


# New output rows start with a strong negative bias so an untrained action is
# almost never sampled while the rest of the checkpoint still plays.
_NEW_ROW_BIAS = -8.0


def _padded_rows(target_value, old_value):
    """Copy old rows/bias into a wider tensor; leave new rows near-unreachable."""
    merged = target_value.clone()
    rows = old_value.shape[0]
    merged[:rows] = old_value.to(dtype=merged.dtype, device=merged.device)
    return merged


def _padded_columns(target_value, old_value):
    """Copy old input columns (scalar features) into a wider first layer."""
    merged = target_value.clone()
    cols = old_value.shape[1]
    merged[:, :cols] = old_value.to(dtype=merged.dtype, device=merged.device)
    merged[:, cols:] = 0.0
    return merged


def load_compatible(net, state):
    """Copy a checkpoint into ``net``, widening heads/features where possible.

    Supports every direction the project needed so far: a 9-way economy head
    into 10/18-way nets, a 7-way production head into 12-way, and 45 policy
    scalars into the 53 used since the economy-structure actions were added.
    Returns ``(old_econ_rows, new_econ_rows)``.
    """
    if isinstance(state, dict) and isinstance(state.get("model"), dict):
        state = state["model"]
    target = net.state_dict()
    old_econ = int(state["econ.weight"].shape[0])
    new_econ = int(target["econ.weight"].shape[0])
    for key, value in state.items():
        if key not in target:
            continue
        if target[key].shape == value.shape:
            target[key] = value
            continue
        if key in ("econ.weight", "econ.bias", "produce.weight",
                   "produce.bias"):
            if value.shape[0] < target[key].shape[0] \
                    and value.shape[1:] == target[key].shape[1:]:
                merged = _padded_rows(target[key], value)
                if key.endswith(".bias"):
                    merged[value.shape[0]:] = _NEW_ROW_BIAS
                target[key] = merged
                continue
        if key == "scalar_fc.0.weight":
            if (value.shape[1] < target[key].shape[1]
                    and value.shape[0] == target[key].shape[0]):
                target[key] = _padded_columns(target[key], value)
                continue
        raise SystemExit(
            f"cannot initialise {key}: checkpoint shape "
            f"{tuple(value.shape)} vs net shape {tuple(target[key].shape)}")
    net.load_state_dict(target)
    return old_econ, new_econ


def _normalise(row):
    """One dump row, or ``None`` when it carries no unit list.

    The admin verb's reply changed shape between runs: early recordings store
    the unit list directly under ``units``, later ones store the Java map
    ``{"units": [...], "funds": <credits>}``.  The loader used to accept only
    the first shape and silently dropped 274 of 354 recorded dumps (the three
    full-length matches), which left the imitation dataset with 76 samples.
    """
    if not isinstance(row, dict) or "game_s" not in row:
        return None
    units = row.get("units")
    funds = row.get("funds")
    if isinstance(units, dict):
        if funds is None:
            funds = units.get("funds")
        units = units.get("units")
    if not isinstance(units, list):
        return None
    row = dict(row)
    row["units"] = units
    if funds is not None:
        row["funds"] = funds
    return row


def load_dumps(path):
    """Rows of one ``ai-dump.jsonl``, sorted by game time."""
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            row = _normalise(row)
            if row is not None:
                rows.append(row)
    rows.sort(key=lambda row: float(row["game_s"]))
    return rows


def load_intents(path):
    """Rows of one ``ai-intent.jsonl`` (built-in AI's own task list), sorted."""
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict) or not isinstance(row.get("intent"), list):
                continue
            try:
                row["game_s"] = float(row.get("game_s", 0.0))
            except (TypeError, ValueError):
                continue
            rows.append(row)
    rows.sort(key=lambda row: row["game_s"])
    return rows


def intent_econ(row):
    """Economy action the AI is *currently trying* to execute, or None."""
    if not row:
        return None
    builds = [item for item in row.get("intent") or ()
              if isinstance(item, dict) and item.get("kind") == "build"]
    planned = None
    # The task the AI is executing now is the label; the "Pre" slots are its
    # queue for later and only stand in when no job is active.
    for item in builds:
        name = item.get("planned") or item.get("secondary")
        if name and str(item.get("state", "")).lower() == "active":
            planned = str(name)
            break
    if not planned:
        for item in builds:
            name = item.get("planned") or item.get("secondary")
            if name:
                planned = str(name)
                break
    if not planned:
        return None
    kind = _building_class(planned)
    if kind is None:
        return None
    # The AI plans a T2/T3 hull by name (``extractorT2``), not with an
    # "upgrade" verb; an existing T1 is upgraded in place, so the label must
    # be the upgrade class.  Tier 1 ("c_turret_t1") is still a fresh build.
    tier = _tier(planned)
    if "upgrade" in planned.lower() or (tier is not None and tier > 1):
        return _UPGRADE_ECON.get(kind)
    return _BUILD_ECON.get(kind)


def _intent_at(intents, times, prev_s, cur_s):
    """Latest intent row in ``(prev_s, cur_s]``."""
    if not times:
        return None
    index = bisect.bisect_right(times, cur_s) - 1
    if index < 0 or times[index] <= prev_s:
        return None
    return intents[index]


def _nearest_snapshot(session, game_s):
    if not session:
        return None
    snaps = session.get("snaps") or []
    if not snaps:
        return None
    best = min(snaps, key=lambda snap: abs(float(snap.get("game_s", 0)) - game_s))
    if abs(float(best.get("game_s", 0)) - game_s) > OPPONENT_MATCH_S:
        return None
    return best


def opponent_units(session, game_s):
    """Our own units from the client recording nearest to ``game_s``."""
    snap = _nearest_snapshot(session, game_s)
    return (snap.get("own") or []) if snap else []


def visible_enemy_units(session, game_s):
    """What our client could actually see at ``game_s`` (fog-limited)."""
    snap = _nearest_snapshot(session, game_s)
    return (snap.get("visible_enemies") or []) if snap else []


def local_team(rows_by_team, session):
    """Which dumped team is the recording's own side (unit ids overlap)."""
    own_ids = set()
    for snap in (session or {}).get("snaps") or ():
        for unit in snap.get("own") or ():
            if unit.get("id") is not None:
                own_ids.add(unit["id"])
        if own_ids:
            break
    if not own_ids:
        return None
    for team, rows in rows_by_team.items():
        if not rows:
            continue
        ids = {unit.get("id") for unit in rows[0].get("units") or ()}
        if own_ids & ids:
            return team
    return None


def synth_snapshots(dumps, session=None, team=None, local=None):
    """Turn AI dumps into snapshot-shaped dicts the featurizer understands.

    ``team`` is the dumped team and ``local`` the recording's own team.  When
    they match (teacher mode: the built-in AI played *our* slot), the opponent
    list must come from the recording's fog-limited ``visible_enemies``, not
    from ``own`` - those ids are the dumped team itself.
    """
    out = []
    for row in dumps:
        game_s = float(row["game_s"])
        if team is not None and local is not None and team == local:
            enemies = visible_enemy_units(session, game_s)
        else:
            enemies = opponent_units(session, game_s)
        out.append({
            "game_s": game_s,
            "team": {"funds": float(row.get("funds", 0.0) or 0.0)},
            "own": row["units"],
            "visible_enemies": enemies,
            "match_id": row.get("match_id"),
        })
    return out


# Extended macro space (see ``rl.ppo.ActorCritic``).  The built-in AI fields air
# factories, mech factories and air hulls; the old 7/5-way labels flattened all
# of them ("airFactory" -> factory, air queue -> nothing), so a student trained
# on this data could not reproduce the deciding part of the AI's play.
_BUILD_ECON = {"extractor": 1, "factory": 2, "turret": 3,
               "airfactory": 7, "mechfactory": 8, "repairbay": 9,
               "fabricator": 10, "commandcenter": 11, "outpost": 12,
               "aaturret": 13, "laserdefence": 14, "experimental": 15}
ECON_CLASSES = len(ECON_NAMES)
_UPGRADE_ECON = {"extractor": 4, "factory": 5, "airfactory": 5,
                 "mechfactory": 5, "turret": 6, "fabricator": 16,
                 "aaturret": 6}
PRODUCE_CLASSES = len(PRODUCE_NAMES)
AIR_ARMY = 5
_SCOUT_ARMY = 6


def _building_class(kind):
    """Sim/econ class of a building type, keeping special factories apart."""
    low = str(kind).lower()
    if "repairbay" in low or "repair_bay" in low:
        return "repairbay"
    if "airfactory" in low:
        return "airfactory"
    if "mechfactory" in low:
        return "mechfactory"
    if "seafactory" in low:
        return "seafactory"
    if "experimentallandfactory" in low:
        return "experimental"
    if "commandcenter" in low:
        return "commandcenter"
    if "fabricator" in low:
        return "fabricator"
    if "outpost" in low:
        return "outpost"
    if "laserdefence" in low or "laser_defence" in low:
        return "laserdefence"
    if "antiair" in low:
        return "aaturret"
    if "extractor" in low:
        return "extractor"
    if "turret" in low or "defence" in low:
        return "turret"
    if "factory" in low:
        return "factory"
    return None


def _tier(kind):
    classified = classify_building(str(kind))
    return classified[1] if classified else None


def _pick(events):
    """Most frequent event; ties break towards the lower action id."""
    counts = {}
    for action in events:
        counts[action] = counts.get(action, 0) + 1
    return min(counts, key=lambda action: (-counts[action], action))


def _econ_label(prev_units, cur_units):
    prev = {u["id"]: u for u in prev_units if u.get("building")}
    builds, upgrades = [], []
    for unit in cur_units:
        if not unit.get("building"):
            continue
        kind = _building_class(unit.get("type"))
        if kind is None:
            continue
        old = prev.get(unit["id"])
        if old is None:
            if kind in _BUILD_ECON:
                builds.append(_BUILD_ECON[kind])
            continue
        old_tier, new_tier = _tier(old.get("type")), _tier(unit.get("type"))
        if (old_tier is not None and new_tier is not None
                and new_tier > old_tier and kind in _UPGRADE_ECON):
            upgrades.append(_UPGRADE_ECON[kind])
    if upgrades:
        return _pick(upgrades)
    if builds:
        return _pick(builds)
    return 0


def _centroid(units):
    points = [u for u in units or () if not u.get("building")
              and u.get("x") is not None and u.get("y") is not None]
    if not points:
        return None
    return (sum(float(u["x"]) for u in points) / len(points),
            sum(float(u["y"]) for u in points) / len(points))


def _army_label(cur):
    """Attack/defend from the AI's unit orders, else what its factories queue.

    Production is checked only when nothing is moving: ``army`` 3/4 already
    keeps training in the executor, while 1/2 does not move the army at all.
    That is why an order to march on our base must win over a queue item.
    """
    own = cur.get("own") or []
    base = next((u for u in own if u.get("building")
                 and "commandcenter" in str(u.get("type", "")).lower()), None)
    base_point = (float(base["x"]), float(base["y"])) if base else None
    enemy_point = _centroid(cur.get("visible_enemies"))
    combat = attack = defense = 0
    for unit in own:
        if unit.get("building") or unit.get("domain") == "build":
            continue
        combat += 1
        order = unit.get("current_order") or {}
        kind = order.get("kind")
        if kind in ("attack_move", "attack"):
            attack += 1
            continue
        if kind != "move" or order.get("x") is None or base_point is None:
            continue
        tx, ty = float(order["x"]), float(order["y"])
        if enemy_point is not None:
            d_enemy = (tx - enemy_point[0]) ** 2 + (ty - enemy_point[1]) ** 2
            d_base = (tx - base_point[0]) ** 2 + (ty - base_point[1]) ** 2
            if d_enemy < d_base:
                attack += 1
            else:
                defense += 1
        else:
            # No enemy in sight: a waypoint far from home is a push, a near
            # one is a hold.  25 cells is the width of the AI's own base area.
            if (tx - base_point[0]) ** 2 + (ty - base_point[1]) ** 2 > 625:
                attack += 1
            else:
                defense += 1
    # One moving unit is not a stance: the AI always has a few.  Require a
    # real share of the army so a stray waypoint does not relabel a quiet
    # production window as an all-out push (measured: the Impossible AI keeps
    # ~51% of its combat units moving towards us in a mirror match).
    if combat and attack / combat >= 0.3:
        return 3
    if combat and defense / combat >= 0.3:
        return 4
    return _queued_kind(own, tier2=False)


def _queued_kind(own, tier2=True):
    """What the AI's factory queues are producing (0 / 1 / 2 / 5 / 6).

    Production is its own decision: the Impossible AI keeps every factory
    busy for the whole match, including while it attacks.  Folding it into
    the stance label made "attack" 86% of the dataset and left the student
    with no way to ask for units at all (its first real 2v2 stood at three
    empty factories and zero combat units at 95 s).

    ``tier2`` adds the heavy/mech/experimental classes used by the 12-way
    production head; the 7-way army head must not see those ids.
    """
    queued = set()
    for unit in own or ():
        for item in unit.get("production_queue") or ():
            kind = classify_unit(str(item.get("unit_type", "")))
            if kind:
                queued.add(kind)
            if tier2:
                t2 = _tier2_produce_class(str(item.get("unit_type", "")))
                if t2 is not None:
                    queued.add(t2)
    if "air" in queued:
        return AIR_ARMY
    for t2 in (9, 8, 7, 11, 10):  # rarest/highest first
        if t2 in queued:
            return t2
    if "artillery" in queued:
        return 2
    if "tank" in queued:
        return 1
    if "scout" in queued:
        return _SCOUT_ARMY
    return 0


def _tier2_produce_class(unit_type):
    """Produce id for the T2/T3 hulls the built-in AI actually fields."""
    low = unit_type.lower()
    if "mammoth" in low or "megatank" in low:
        return 9
    if "lasertank" in low or "plasma" in low:
        return 8
    if "experimental" in low:
        return 11
    if "mech" in low:
        return 10
    if "heavytank" in low or "heavyhovertank" in low or "tankdestroyer" in low:
        return 7
    return None


def label_ai(prev, cur):
    """``(econ, army, produce)`` the built-in AI plays with between two dumps."""
    return (_econ_label(prev.get("own") or (), cur.get("own") or ()),
            _army_label(cur),
            _queued_kind(cur.get("own") or ()))


def _weakened(snap, rng, keep_prob):
    """A copy of the teacher's state with random buildings/units removed.

    The teacher's own state is far richer than a student's early game (forty
    buildings versus three).  Behaviour cloning on the rich state alone makes
    the net treat "few buildings" as out of distribution and default to "do
    nothing".  Dropping a random subset of its units produces plausible weaker
    states for the *same* next action, which is what a behind student sees.
    The command centre is always kept so the state stays legal.
    """
    own = []
    for unit in snap.get("own") or ():
        is_centre = (unit.get("building")
                     and "commandcenter" in str(unit.get("type", "")).lower())
        if is_centre or rng.random() < keep_prob:
            own.append(unit)
    copy = dict(snap)
    copy["own"] = own
    return copy


def build_dataset(dumps, session=None, min_dt=MIN_PAIR_DT, max_dt=MAX_PAIR_DT,
                  team=None, local=None, augment=0, seed=0, persist_s=0.0,
                  intents=None, group=None):
    """Return the BC tensors for one AI dump stream (or ``None``).

    ``persist_s`` keeps the last economy event as the label for that many game
    seconds.  A dump pair only sees a building when it *completes*, so the raw
    label is zero for most windows even though the AI is building all the
    time; the policy then learns "idle" and only fires on the rare event.  A
    real build takes ~10 s, so the same event is the right target across those
    windows.
    """
    if session is None or not session.get("map"):
        return None
    snaps = synth_snapshots(dumps, session, team=team, local=local)
    map_info = session["map"]
    rng = np.random.default_rng(seed)
    scalars, grids, econ, army, produce = [], [], [], [], []
    intent_times = [row["game_s"] for row in intents or ()]
    last_econ, last_econ_s = 0, -1e9
    for index, prev in enumerate(snaps):
        cur = None
        for later in snaps[index + 1:]:
            dt = later["game_s"] - prev["game_s"]
            if dt > max_dt:
                break
            if dt >= min_dt:
                cur = later
                break
        if cur is None:
            continue
        e, a, q = label_ai(prev, cur)
        # The AI's own build job names the building *before* it completes, so
        # it is a denser and more faithful label than the completion diff.
        planned = intent_econ(_intent_at(intents or (), intent_times,
                                         float(prev["game_s"]),
                                         float(cur["game_s"])))
        if planned is not None:
            e = planned
        elif persist_s > 0.0:
            if e != 0:
                last_econ, last_econ_s = e, float(cur["game_s"])
            elif float(cur["game_s"]) - last_econ_s <= persist_s:
                e = last_econ
        states = [prev]
        for _ in range(max(0, int(augment))):
            states.append(_weakened(prev, rng, float(rng.uniform(0.35, 0.95))))
        for state in states:
            obs = featurize(map_info, state, side="local")
            scalars.append(obs["scalars"])
            grids.append(obs["grid"])
            econ.append(e)
            army.append(a)
            produce.append(q)
    if not scalars:
        return None
    match_id = next((row.get("match_id") for row in dumps
                     if row.get("match_id")), None)
    return {
        "scalars": np.array(scalars, dtype=np.float32),
        "grid": np.array(grids, dtype=np.float32),
        "econ": np.array(econ, dtype=np.int64),
        "army": np.array(army, dtype=np.int64),
        "produce": np.array(produce, dtype=np.int64),
        # A random split of windows from one match puts neighbouring seconds
        # on both sides, which measures memorisation of that trajectory.
        # Keeping the match id per sample allows a whole-match holdout.
        "groups": np.array([(group or match_id) or ""] * len(econ), dtype=object),
    }


def build_recording_dataset(session, min_dt=MIN_PAIR_DT, max_dt=MAX_PAIR_DT,
                            augment=0, seed=0, persist_s=0.0, group=None,
                            intents=None):
    """Teacher samples from the client recording itself (2 Hz).

    In teacher mode the recorded local player *is* the built-in AI, so its own
    snapshots carry the same facts as ``dump`` replies - buildings, production
    queues, unit orders, credits - but at 2 Hz instead of one row every two
    seconds.  The dumps stay useful because they ignore fog for the enemy
    side; the recording only sees what the teacher saw.
    """
    if not session or not session.get("map"):
        return None
    snaps = session.get("snaps") or []
    map_info = session["map"]
    rng = np.random.default_rng(seed)
    scalars, grids, econ, army, produce = [], [], [], [], []
    intent_times = [row["game_s"] for row in intents or ()]
    last_econ, last_econ_s = 0, -1e9
    for index, prev in enumerate(snaps):
        cur = None
        for later in snaps[index + 1:]:
            dt = float(later.get("game_s", 0)) - float(prev.get("game_s", 0))
            if dt > max_dt:
                break
            if dt >= min_dt:
                cur = later
                break
        if cur is None:
            continue
        e, a, q = label_ai(prev, cur)
        planned = intent_econ(_intent_at(intents or (), intent_times,
                                         float(prev.get("game_s", 0)),
                                         float(cur.get("game_s", 0))))
        if planned is not None:
            e = planned
        elif persist_s > 0.0:
            if e != 0:
                last_econ, last_econ_s = e, float(cur.get("game_s", 0))
            elif float(cur.get("game_s", 0)) - last_econ_s <= persist_s:
                e = last_econ
        states = [prev]
        for _ in range(max(0, int(augment))):
            states.append(_weakened(prev, rng, float(rng.uniform(0.35, 0.95))))
        for state in states:
            obs = featurize(map_info, state, side="local")
            scalars.append(obs["scalars"])
            grids.append(obs["grid"])
            econ.append(e)
            army.append(a)
            produce.append(q)
    if not scalars:
        return None
    match_id = session.get("match_id")
    return {
        "scalars": np.array(scalars, dtype=np.float32),
        "grid": np.array(grids, dtype=np.float32),
        "econ": np.array(econ, dtype=np.int64),
        "army": np.array(army, dtype=np.int64),
        "produce": np.array(produce, dtype=np.int64),
        "groups": np.array([(group or match_id) or ""] * len(econ),
                           dtype=object),
    }


def _wants_recordings(use_recordings, path):
    if callable(use_recordings):
        return bool(use_recordings(str(path)))
    return bool(use_recordings)


def build_all(dump_paths, session_paths=(), teams=None, augment=0, seed=0,
              persist_s=0.0, use_recordings=False):
    """Concatenate datasets; each match is paired with its own recording.

    ``teams`` filters the dumped team ids (``None`` keeps every team).  A file
    holding both teams is split: each stream is paired with the recording on
    its own, so per-team labels and fog views stay separate.  A file holding
    several matches (one loop run) is split per ``match_id`` too: the fog view
    of a dump row must come from the recording of the *same* match, and every
    match restarts its clock at zero.
    """
    sessions = load_sessions(list(session_paths))
    merged = None
    used = 0
    recorded = set()
    for path in dump_paths:
        dumps = load_dumps(path)
        if len(dumps) < 2:
            continue
        intent_path = os.path.join(os.path.dirname(path), "ai-intent.jsonl")
        intents = load_intents(intent_path) if os.path.exists(intent_path) else []
        intents_by_match = {}
        for row in intents:
            intents_by_match.setdefault(row.get("match_id"), []).append(row)
        # The dump and its recording live in sibling directories with the
        # same run name (skirmish-x and skirmish-x-bot), so pair by that.
        run = os.path.basename(os.path.dirname(path))
        candidates = [candidate for candidate in sessions
                      if run in os.path.abspath(candidate["path"]).replace("\\", "/")]
        if not candidates:
            continue
        by_match = {}
        for row in dumps:
            by_match.setdefault(row.get("match_id"), []).append(row)
        for match_id, match_rows in by_match.items():
            if len(match_rows) < 2:
                continue
            session = None
            if match_id is not None:
                session = next((candidate for candidate in candidates
                                if candidate.get("match_id") == match_id), None)
            if session is None and len(by_match) == 1:
                # Dumps written before match ids existed: a lone stream can
                # only belong to the lone recording of this run.
                session = candidates[0]
            if session is None:
                # Without the matching recording there is no map and no fog.
                continue
            rows_by_team = {}
            for row in match_rows:
                rows_by_team.setdefault(row.get("team"), []).append(row)
            local = local_team(rows_by_team, session)
            for team, team_rows in sorted(rows_by_team.items(),
                                          key=lambda item: str(item[0])):
                if teams is not None and team not in teams:
                    continue
                if len(team_rows) < 2:
                    continue
                team_intents = [row for row in intents_by_match.get(match_id, ())
                                if row.get("team") == team]
                data = build_dataset(team_rows, session, team=team, local=local,
                                     augment=augment, seed=int(seed) + used,
                                     persist_s=persist_s, intents=team_intents,
                                     group="%s:%s" % (run, match_id))
                if data is None:
                    continue
                used += 1
                merged = _merge(merged, data)
            key = (session.get("path"), match_id)
            if key not in recorded and _wants_recordings(
                    use_recordings, session.get("path", "")):
                # Same match, denser stream: see ``build_recording_dataset``.
                recorded.add(key)
                data = build_recording_dataset(
                    session, augment=augment, seed=int(seed) + used,
                    persist_s=persist_s, group="%s:%s" % (run, match_id),
                    intents=[row for row in intents_by_match.get(match_id, ())
                             if local is None or row.get("team") == local])
                if data is not None:
                    used += 1
                    merged = _merge(merged, data)
    return merged, used


def _merge(merged, data):
    if merged is None:
        return data
    for key in ("scalars", "grid", "econ", "army", "produce", "groups"):
        merged[key] = np.concatenate([merged[key], data[key]])
    return merged


def split_holdout(data, val_frac=0.2, seed=0, by_group=False):
    """Split one dataset into (train, val) dicts.

    ``by_group`` keeps every sample of a match on one side, so the held-out
    accuracy answers "would this student reproduce the teacher on a match it
    has never seen" instead of "does it remember this trajectory".
    """
    n = len(data["econ"])

    def pick(mask):
        # Every head's targets travel with the split; dropping ``produce``
        # here silently trained only two of the three heads.
        keys = [key for key in ("scalars", "grid", "econ", "army", "produce")
                if key in data]
        return {key: data[key][mask] for key in keys}

    groups = data.get("groups")
    if by_group and groups is not None:
        labels = np.asarray(groups)
        unique = sorted({str(label) for label in labels.tolist()})
        if len(unique) >= 2:
            order = np.random.default_rng(seed).permutation(len(unique))
            chosen, counted = set(), 0
            for index in order:
                if counted >= n * float(val_frac) and chosen:
                    break
                chosen.add(unique[index])
                counted += int((labels == unique[index]).sum())
            mask = np.isin(labels, sorted(chosen))
            if mask.any() and not mask.all():
                return pick(~mask), pick(mask)

    order = np.random.default_rng(seed).permutation(n)
    cut = max(1, int(n * float(val_frac)))
    val_idx, train_idx = order[:cut], order[cut:]
    return pick(train_idx), pick(val_idx)


@torch.no_grad()
def accuracy(net, data, device="cpu"):
    """Held-out accuracy of every head (the training print is on train data)."""
    device = torch.device(device)
    net.eval()
    exact = agreem = produced = 0
    scalars = torch.as_tensor(data["scalars"], device=device)
    grids = torch.as_tensor(data["grid"], device=device)
    for start in range(0, len(data["econ"]), 256):
        out = net(scalars[start:start + 256], grids[start:start + 256])
        logits_e, logits_a = out[0], out[1]
        pred_e = logits_e.argmax(-1).cpu().numpy()
        pred_a = logits_a.argmax(-1).cpu().numpy()
        target_e = data["econ"][start:start + 256]
        target_a = data["army"][start:start + 256]
        exact += int((pred_e == target_e).sum())
        agreem += int((pred_a == target_a).sum())
        if len(out) == 4 and "produce" in data:
            pred_p = out[2].argmax(-1).cpu().numpy()
            produced += int((pred_p == data["produce"][start:start + 256]).sum())
    net.train()
    n = max(1, len(data["econ"]))
    perf = {"econ": exact / n, "army": agreem / n}
    if net.produce is not None:
        perf["produce"] = produced / n
    return perf


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dumps", default="rl/runs/*/ai-dump.jsonl")
    ap.add_argument("--sessions", default="rl/runs/*/session-*.jsonl")
    ap.add_argument("--out", default="rl/runs/ai_bc")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-4,
                    help="Adam step; the 1M-parameter net is stable at 1e-4 "
                         "on the few-thousand-sample teacher sets")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--teams", default=None,
                    help="comma-separated dumped team ids to train on "
                         "(default: every team in the files)")
    ap.add_argument("--augment", type=int, default=0,
                    help="extra weakened-state copies per sample (0 = off)")
    ap.add_argument("--persist", type=float, default=0.0, dest="persist_s",
                    help="keep the last economy event as the label for this "
                         "many game seconds (a real build takes ~10 s)")
    ap.add_argument("--group-holdout", action="store_true",
                    help="hold out whole matches (honest across-match "
                         "generalisation) instead of random windows")
    ap.add_argument("--from-recordings", action="store_true",
                    help="also label the recorded local player's own 2 Hz "
                         "snapshots (teacher mode: that player is the AI)")
    ap.add_argument("--recordings-glob", default="*",
                    help="only label recordings whose path matches this glob "
                         "(default *); use *teacher* when DAgger sessions hold "
                         "the student's play, not the teacher's")
    ap.add_argument("--init", default=None,
                    help="initialise the net from a checkpoint "
                         "(e.g. rl/runs/teacher_bc_r6/pretrained.pt) instead "
                         "of training a fresh net")
    ap.add_argument("--weight-power", type=float, default=1.0,
                    help="inverse-frequency class weight exponent (1 = full "
                         "rebalancing, 0 = natural label frequencies)")
    ap.add_argument("--eval-every", type=int, default=10,
                    help="held-out joint eval every N epochs (0 disables)")
    ap.add_argument("--patience", type=int, default=5,
                    help="stop after N evals without an improvement")
    ap.add_argument("--select",
                    choices=("joint", "build_f1", "econ_macro_f1"),
                    default="joint",
                    help="held-out score used to keep the best epoch; "
                         "build_f1 is not fooled by always answering no-op, "
                         "econ_macro_f1 gives every used building class equal "
                         "weight so rare buildings are learned too")
    ap.add_argument("--allow-regress", action="store_true",
                    help="keep the best training epoch even when it scores "
                         "below the starting checkpoint; for inspecting what "
                         "a fine-tune learned, not for deployment")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    teams = None
    if args.teams:
        teams = {int(part) for part in args.teams.replace(",", " ").split()}
    use_recordings = False
    if args.from_recordings:
        pattern = args.recordings_glob

        def use_recordings(path):
            return fnmatch(str(path).replace("\\", "/"), pattern)
    data, runs = build_all(expand_paths(args.dumps),
                           expand_paths(args.sessions), teams=teams,
                           augment=args.augment, seed=args.seed,
                           persist_s=args.persist_s,
                           use_recordings=use_recordings)
    if data is None:
        raise SystemExit("no usable ai-dump samples (need dump + recording)")
    print(f"{runs} dump runs, {len(data['econ'])} samples", flush=True)

    net = ActorCritic(n_scalars=int(data["scalars"].shape[1]),
                      in_channels=int(data["grid"].shape[1]),
                      produce_classes=(PRODUCE_CLASSES
                                       if "produce" in data else 0),
                      econ_classes=ECON_CLASSES
                      ).to(torch.device(args.device))
    if args.init:
        old_econ, new_econ = load_compatible(
            net, torch.load(args.init, map_location="cpu"))
        print(f"initialised from {args.init} "
              f"(econ head {old_econ} -> {new_econ})", flush=True)
    if args.group_holdout:
        print(f"matches {sorted({str(g) for g in data['groups'].tolist()})}",
              flush=True)
    train, val = split_holdout(data, val_frac=0.2, seed=args.seed,
                               by_group=args.group_holdout)
    baseline = decision_metrics(net, val, args.device)
    print(f"baseline {args.select} {baseline[args.select]:.3f} "
          f"build {baseline['econ_rate_pred']:.3f}/"
          f"{baseline['econ_rate_label']:.3f} "
          f"f1 {baseline['build_f1']:.3f}", flush=True)
    if args.allow_regress:
        print("allow-regress: best training epoch wins even if it is worse "
              "than the starting checkpoint", flush=True)
    train_stage(net, train, args.epochs, lr=args.lr, device=args.device,
                tag="ai", weight_power=args.weight_power, val=val,
                eval_every=args.eval_every, patience=args.patience,
                baseline_score=(None if args.allow_regress
                                else baseline[args.select]),
                select=args.select)
    perf_val = accuracy(net, val, args.device)
    print(f"held-out ({len(val['econ'])} samples): "
          + " ".join(f"{key} {value:.3f}" for key, value in perf_val.items()),
          flush=True)
    metrics = decision_metrics(net, val, args.device)
    produce = (f" produce {metrics['produce_acc']:.3f}"
               if "produce_acc" in metrics else "")
    print(f"held-out ({metrics['n']} samples): econ {metrics['econ_acc']:.3f} "
          f"army {metrics['army_acc']:.3f}{produce} | build rate "
          f"{metrics['econ_rate_pred']:.3f}/{metrics['econ_rate_label']:.3f} "
          f"(pred/label) | joint {metrics['joint']:.3f}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "pretrained.pt")
    torch.save({"model": net.state_dict(), "iter": 0}, path)
    perf = benchmark(net, args.device)
    print(f"saved {path}", flush=True)
    print(f"latency: mean {perf['mean_ms']:.2f}ms "
          f"p95 {perf['p95_ms']:.2f}ms", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
