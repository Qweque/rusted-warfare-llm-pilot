"""A small, fast, randomised real-time strategy environment.

The point is not to be a faithful clone of Rusted Warfare, but to keep its
macro decisions (economy vs. army, when to expand, when to upgrade the money
buildings, when to commit) while stepping fast enough for reinforcement
learning.  Unit prices / hp / damage / range / upgrade chains come from the
game's own .ini files (see stats.py).

Rules modelled after the real game:

* Income comes only from extractors.  Extractors are built on resource pools
  and can be upgraded T1 -> T2 -> T3 (and factories / turrets to T2).  Killing
  enemy units or buildings yields **no** resources and no reward.
* A match is won by destroying **all enemy units and buildings** (the real
  game's team-defeat check: any surviving unit, building included, keeps the
  team alive).  A timeout is a draw; how long a side survives is not a result.
* The map layout (base positions, resource pools) is sampled randomly for every
  episode.  There is no mirror symmetry and observations are not rotated.
* Observations are fog-limited like a real client: enemy units/buildings are
  counted (and drawn on the grid) only while one of the observing player's own
  units or buildings can see them.

Policy interface (multi-discrete, per player, decided every ``DECISION_DT``):

    econ  0 = nothing
          1 = build extractor        2 = build factory      3 = build turret
          4 = upgrade extractor      5 = upgrade factory    6 = upgrade turret
          7 = build air factory      8 = build mech factory 9 = build repair bay
    army  0 = nothing
          1 = train tank             2 = train artillery
          3 = attack                 4 = defend
          5 = train air + ground     6 = train scout
    produce (optional third tuple element, real-game policy only)
          0 = nothing  1 = tank  2 = artillery
          3/4 = keep producing a tank (stance is the army head)
          5 = air + ground        6 = scout

Upgrades are issued against the lowest-tier building of that kind that is not
already being upgraded; a free builder walks over and performs the work.

When a decision is a 2-tuple ``(econ, army)`` the army id keeps its original
combined meaning (production *or* stance), so older checkpoints/tests behave
exactly as before.  A 3-tuple ``(econ, army, produce)`` makes production a
separate head: ``army`` then means stance only (3/4), like the real policy.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .stats import BUILDING_KINDS, UNITS, upgrade_of

WORLD = 1024.0
DT = 0.1
DECISION_DT = 2.0
TICKS_PER_DECISION = int(round(DECISION_DT / DT))
MAX_TIME = 600.0
# Measured on a real 1v1 Impossible skirmish (2026-11-29): each side starts
# with 4000 credits and, with no extractor at all, credits grow by ~29 per
# second.  The old 1500 / extractor-only economy made both sides in the
# simulator roughly four times poorer than the real game, so the learner never
# faced (or built) the hundred-unit armies a real Impossible AI fields.
START_CREDITS = 4000.0
BASE_INCOME = 29.0
# A real 1v1 Impossible AI never stops replacing builders; measured matches
# show it rebuilding engineers right after a raid.  The simulator has no
# "train builder" macro action, so a lost builder is replaced automatically at
# the base after this delay (one at a time, up to the starting pair).  Without
# this, killing both builders ended all enemy construction, which made raids a
# guaranteed win in the simulator but worthless against the real AI.
BUILDER_RESPAWN_S = 20.0
GRID = 8
# 1 map cell = 20 world units (game rule); the real featurizer works in cells.
WORLD_UNITS_PER_CELL = 20.0

BUILD_ACTIONS = {1: "extractor", 2: "factory", 3: "turret",
                 7: "airfactory", 8: "mechfactory", 9: "repairbay"}
UPGRADE_ACTIONS = {4: "extractor", 5: "factory", 6: "turret"}
GROUND_FACTORIES = ("factory", "factory2", "mechfactory")
AIR_FACTORIES = ("airfactory",)
# Repair bay: 2% of max hp per second within 100 world units (assumption; the
# game's help text only says "repairs units", no rate is exposed).
REPAIR_RADIUS = 100.0
REPAIR_RATE = 0.02
# real_bc.featurize counts enemies within 25 map cells of the own base.
NEAR_BASE_RADIUS = 25.0 * WORLD_UNITS_PER_CELL


@dataclass
class Unit:
    uid: int
    owner: int
    kind: str
    x: float
    y: float
    hp: float
    cooldown: float = 0.0
    order: str = "defend"  # idle | attack | defend
    alive: bool = True


@dataclass
class Building:
    uid: int
    owner: int
    kind: str
    x: float
    y: float
    hp: float
    pool: int = -1
    queue: list = field(default_factory=list)
    progress: float = 0.0
    cooldown: float = 0.0
    alive: bool = True


@dataclass
class BuildTask:
    builder: int
    owner: int
    kind: str
    x: float
    y: float
    pool: int
    timer: float
    total: float


@dataclass
class UpgradeTask:
    builder: int
    owner: int
    target_uid: int
    kind: str  # tier being upgraded into
    timer: float
    total: float


def _dist(ax, ay, bx, by):
    return math.hypot(ax - bx, ay - by)


def _is_factory(kind):
    return (kind.startswith("factory") or kind.startswith("airfactory")
            or kind.startswith("mechfactory"))


def _can_attack(attacker_kind, target_kind):
    """Weapon can legally hit ``target_kind`` (air vs ground)."""
    attacker = UNITS[attacker_kind]
    target = UNITS[target_kind]
    return (attacker.can_attack_air if target.is_air
            else attacker.can_attack_ground)


class RtsEnv:
    def __init__(self, seed: int = 0, max_time: float = MAX_TIME, shading: float = 0.0,
                 potential: float = 0.0, gamma: float = 0.995, rich: bool = False):
        # ``shading``/``potential`` are kept for experiments but default to 0:
        # the real game gives nothing for kills, so the default objective is
        # the plain win/loss signal.
        self.rng = random.Random(seed)
        self.max_time = max_time
        self.shading = shading
        self.potential = potential
        self.gamma = gamma
        self.rich = rich
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self):
        self.time = 0.0
        self.done = False
        self.winner: Optional[int] = None
        self._uid = 0
        self._tick_count = 0
        self._targets = {}
        self.credits = [START_CREDITS, START_CREDITS]
        self.income_mult = [1.0, 1.0]
        self.stance = ["defend", "defend"]
        self.units: list[Unit] = []
        self.buildings: list[Building] = []
        self.tasks: list[BuildTask] = []
        self.upgrades: list[UpgradeTask] = []
        self.pools: list[Optional[int]] = []
        self.pool_pos: list[tuple[float, float]] = []
        self.value_lost = [0.0, 0.0]
        self.value_killed = [0.0, 0.0]
        self.builder_respawn = [0.0, 0.0]
        self._sample_layout()

        for owner in (0, 1):
            bx, by = self.base[owner]
            # A small starting base: one factory (the main structure) and one
            # extractor on the closest free pool, plus builders and defenders.
            self._add_building(owner, "factory", bx, by, -1)
            self._spawn_unit(owner, "builder", bx - 34.0, by + 46.0)
            self._spawn_unit(owner, "builder", bx + 34.0, by + 46.0)
            self._spawn_unit(owner, "tank", bx - 34.0, by - 46.0)
            self._spawn_unit(owner, "tank", bx + 34.0, by - 46.0)
            pool = self._nearest_free_pool(bx, by)
            if pool is not None:
                self._add_building(owner, "extractor", self.pool_pos[pool][0],
                                   self.pool_pos[pool][1], pool)
        return self.observe()

    def _sample_layout(self):
        """Random base positions and resource pools; no mirror symmetry."""
        margin = 90.0
        for _ in range(100):
            if self.rng.random() < 0.5:
                # Left vs right.
                b0 = (self.rng.uniform(90, 270), self.rng.uniform(150, WORLD - 150))
                b1 = (self.rng.uniform(WORLD - 270, WORLD - 90),
                      self.rng.uniform(150, WORLD - 150))
            else:
                # Bottom vs top.
                b0 = (self.rng.uniform(150, WORLD - 150), self.rng.uniform(90, 270))
                b1 = (self.rng.uniform(150, WORLD - 150),
                      self.rng.uniform(WORLD - 270, WORLD - 90))
            if _dist(b0[0], b0[1], b1[0], b1[1]) >= 540:
                break
        self.base = [b0, b1]

        # Resource pools are limited, like a real map: four near each base plus
        # two contested ones in the middle.  Once a side runs out of good pools,
        # upgrading an extractor is the only way to grow income.
        self.pool_pos = []

        def add_pool(p, min_base=170.0):
            if not (margin < p[0] < WORLD - margin and margin < p[1] < WORLD - margin):
                return
            if any(_dist(p[0], p[1], q[0], q[1]) < 110 for q in self.pool_pos):
                return
            if any(_dist(p[0], p[1], b[0], b[1]) < min_base for b in self.base):
                return
            self.pool_pos.append(p)

        for b in self.base:
            for _ in range(4):
                for _attempt in range(200):
                    angle = self.rng.uniform(0, math.tau)
                    dist = self.rng.uniform(230, 430)
                    p = (b[0] + math.cos(angle) * dist, b[1] + math.sin(angle) * dist)
                    before = len(self.pool_pos)
                    add_pool(p)
                    if len(self.pool_pos) > before:
                        break
        center_x = sum(b[0] for b in self.base) / 2.0
        center_y = sum(b[1] for b in self.base) / 2.0
        for _ in range(2):
            for _attempt in range(200):
                p = (center_x + self.rng.uniform(-160, 160),
                     center_y + self.rng.uniform(-160, 160))
                before = len(self.pool_pos)
                add_pool(p)
                if len(self.pool_pos) > before:
                    break
        self.pools = [None] * len(self.pool_pos)

    # ------------------------------------------------------------------ public
    def observe(self, rich=None):
        """Default = original 24/5 observation; ``rich=True`` matches real_bc."""
        if rich is None:
            rich = self.rich
        return (self._observe_player(0, rich=rich),
                self._observe_player(1, rich=rich))

    def step(self, actions):
        """actions: ((econ0, army0[, produce0]), (econ1, army1[, produce1])).

        Returns obs, rewards, done, info.
        """
        phi_before = None
        if self.potential:
            phi_before = [self._asset_value(0), self._asset_value(1)]
        for owner in (0, 1):
            decision = actions[owner]
            econ, army = int(decision[0]), int(decision[1])
            produce = int(decision[2]) if len(decision) > 2 else None
            self._apply_econ(owner, econ)
            if produce is None:
                self._apply_army(owner, army)
            else:
                # Separate production head: army is stance only, as in
                # bridge.action_mapping (produce drives the factories).
                if army in (3, 4):
                    self._set_stance(owner, "attack" if army == 3 else "defend")
                self._apply_produce(owner, produce)

        for _ in range(TICKS_PER_DECISION):
            if self.done:
                break
            self._tick(DT)

        rewards = [0.0, 0.0]
        if self.potential:
            # Own-wealth potential only.  It never rewards killing anything;
            # it only smooths "grow your economy" so learning is not purely
            # terminal.  Disabled by default.
            for owner in (0, 1):
                phi_after = self._asset_value(owner) / 4000.0
                phi_pre = phi_before[owner] / 4000.0
                rewards[owner] += self.potential * (self.gamma * phi_after - phi_pre)
        if self.done:
            if self.winner == 0:
                rewards[0] += 1.0
                rewards[1] -= 1.0
            elif self.winner == 1:
                rewards[0] -= 1.0
                rewards[1] += 1.0
        return self.observe(), tuple(rewards), self.done, {"winner": self.winner, "time": self.time}

    def snapshot(self):
        """Cheap description used by scripts, logs and tests."""
        return {
            "time": self.time,
            "done": self.done,
            "winner": self.winner,
            "credits": list(self.credits),
            "units": {
                o: {k: sum(1 for u in self.units if u.alive and u.owner == o and u.kind == k)
                    for k in ("builder", "tank", "artillery", "helicopter", "scout")}
                for o in (0, 1)
            },
            "buildings": {
                o: {k: sum(1 for b in self.buildings
                           if b.alive and b.owner == o and b.kind == k)
                    for k in BUILDING_KINDS}
                for o in (0, 1)
            },
        }

    # ------------------------------------------------------------------ economy
    def _apply_econ(self, owner: int, choice: int):
        if choice in BUILD_ACTIONS:
            self._start_build(owner, BUILD_ACTIONS[choice])
        elif choice in UPGRADE_ACTIONS:
            self._start_upgrade(owner, UPGRADE_ACTIONS[choice])

    def _start_build(self, owner, kind):
        builder = self._free_builder(owner)
        if builder is None or self.credits[owner] < UNITS[kind].price:
            return
        site = self._site_for(owner, kind)
        if site is None:
            return
        x, y, pool = site
        self.credits[owner] -= UNITS[kind].price
        self.tasks.append(BuildTask(builder.uid, owner, kind, x, y, pool,
                                    0.0, UNITS[kind].build_time))

    def _start_upgrade(self, owner, kind):
        target = self._upgrade_target(owner, kind)
        if target is None:
            return
        next_kind, price, seconds, building = target
        builder = self._free_builder(owner)
        if builder is None or self.credits[owner] < price:
            return
        self.credits[owner] -= price
        self.upgrades.append(UpgradeTask(builder.uid, owner, building.uid,
                                         next_kind, 0.0, seconds))

    def _upgrade_target(self, owner, kind):
        """Lowest-tier upgradable building of ``kind`` that is not already busy."""
        busy = {task.target_uid for task in self.upgrades}
        best = None
        for building in self.buildings:
            if not building.alive or building.owner != owner or building.uid in busy:
                continue
            if not building.kind.startswith(kind):
                continue
            up = upgrade_of(building.kind)
            if up is None:
                continue
            key = (UNITS[building.kind].tier, building.uid)
            if best is None or key < best[0]:
                best = (key, up + (building,))
        if best is None:
            return None
        return best[1]

    def _busy_builders(self):
        busy = {t.builder for t in self.tasks}
        busy.update(t.builder for t in self.upgrades)
        return busy

    def _free_builder(self, owner):
        busy = self._busy_builders()
        for unit in self.units:
            if (unit.alive and unit.owner == owner and unit.kind == "builder"
                    and unit.uid not in busy):
                return unit
        return None

    def _site_for(self, owner, kind):
        bx, by = self.base[owner]
        if kind == "extractor":
            pool = self._nearest_free_pool(
                bx, by, reserved={t.pool for t in self.tasks if t.pool >= 0})
            if pool is None:
                return None
            return self.pool_pos[pool][0], self.pool_pos[pool][1], pool
        ex, ey = self.base[1 - owner]
        dx, dy = ex - bx, ey - by
        norm = max(1e-6, math.hypot(dx, dy))
        lead = 150.0 if kind == "turret" else 60.0
        anchor_x = bx + dx / norm * lead
        anchor_y = by + dy / norm * lead
        radius = UNITS[kind].radius
        best = None
        for ox in range(-320, 321, 56):
            for oy in range(-320, 321, 56):
                x, y = bx + ox, by + oy
                if not (radius + 8.0 < x < WORLD - radius - 8.0):
                    continue
                if not (radius + 8.0 < y < WORLD - radius - 8.0):
                    continue
                if not self._area_free(x, y, radius):
                    continue
                score = _dist(x, y, anchor_x, anchor_y)
                if best is None or score < best[0]:
                    best = (score, x, y)
        if best is None:
            return None
        return best[1], best[2], -1

    def _area_free(self, x, y, radius):
        for building in self.buildings:
            if building.alive and _dist(x, y, building.x, building.y) < \
                    radius + UNITS[building.kind].radius + 4.0:
                return False
        for task in self.tasks:
            if _dist(x, y, task.x, task.y) < radius + UNITS[task.kind].radius + 4.0:
                return False
        for px, py in self.pool_pos:
            if _dist(x, y, px, py) < radius + 20.0:
                return False
        return True

    def _nearest_free_pool(self, x, y, reserved=frozenset()):
        best, best_d = None, 1e18
        for i, point in enumerate(self.pool_pos):
            if self.pools[i] is not None or i in reserved:
                continue
            d = _dist(x, y, point[0], point[1])
            if d < best_d:
                best, best_d = i, d
        return best

    def _apply_army(self, owner: int, choice: int):
        """Legacy combined army head: 1/2/5/6 produce, 3/4 set stance."""
        if choice in (3, 4):
            self._set_stance(owner, "attack" if choice == 3 else "defend")
        elif choice in (1, 2, 5, 6):
            self._apply_produce(owner, choice)

    def _set_stance(self, owner: int, stance: str):
        self.stance[owner] = stance
        for unit in self.units:
            if unit.alive and unit.owner == owner and unit.kind != "builder":
                unit.order = stance

    def _apply_produce(self, owner: int, choice: int):
        """Training choice, shared by the legacy army head and produce head."""
        if choice == 1:
            self._queue_unit(owner, GROUND_FACTORIES, "tank")
        elif choice == 2:
            self._queue_unit(owner, GROUND_FACTORIES, "artillery")
        elif choice == 5:
            self._queue_unit(owner, GROUND_FACTORIES, "tank")
            self._queue_unit(owner, AIR_FACTORIES, "helicopter")
        elif choice == 6:
            self._queue_unit(owner, GROUND_FACTORIES, "scout")
        elif choice in (3, 4):
            # The real planner keeps factories busy while attacking/defending.
            self._queue_unit(owner, GROUND_FACTORIES, "tank")

    def _queue_unit(self, owner: int, kinds, unit_kind: str):
        price = UNITS[unit_kind].price
        for building in self.buildings:
            if not (building.alive and building.owner == owner):
                continue
            if not any(building.kind.startswith(kind) for kind in kinds):
                continue
            cap = 4 if building.kind.endswith("2") else 3
            if len(building.queue) < cap and self.credits[owner] >= price:
                self.credits[owner] -= price
                building.queue.append(unit_kind)

    # ------------------------------------------------------------------ engine
    def _tick(self, dt):
        self.time += dt
        self._tick_count += 1
        if self._tick_count % 5 == 0:
            self._refresh_targets()

        alive_buildings = [False, False]
        for building in self.buildings:
            if building.alive:
                alive_buildings[building.owner] = True
        for owner in (0, 1):
            if alive_buildings[owner]:
                self.credits[owner] += (
                    BASE_INCOME * self.income_mult[owner] * dt)

        for building in self.buildings:
            if not building.alive:
                continue
            stats = UNITS[building.kind]
            if stats.income > 0.0:
                self.credits[building.owner] += (
                    stats.income * self.income_mult[building.owner] * dt)
            elif _is_factory(building.kind) and building.queue:
                kind = building.queue[0]
                building.progress += dt
                if building.progress >= UNITS[kind].build_time:
                    building.progress -= UNITS[kind].build_time
                    building.queue.pop(0)
                    owner = building.owner
                    self._spawn_unit(owner, kind, building.x, building.y + 30)
                    newborn = self.units[-1]
                    newborn.order = self.stance[owner]

        # construction
        finished = []
        for task in self.tasks:
            builder = self._unit_by_uid(task.builder)
            if builder is None:
                finished.append(task)
                continue
            if _dist(builder.x, builder.y, task.x, task.y) > 16.0:
                self._move_toward(builder, task.x, task.y, dt, multiplier=1.4)
            else:
                task.timer += dt
                if task.timer >= task.total:
                    self._add_building(task.owner, task.kind, task.x, task.y, task.pool)
                    finished.append(task)
        for task in finished:
            if task in self.tasks:
                self.tasks.remove(task)

        # upgrades
        finished_up = []
        for up in self.upgrades:
            builder = self._unit_by_uid(up.builder)
            target = self._building_by_uid(up.target_uid)
            if builder is None or target is None:
                finished_up.append(up)
                continue
            if _dist(builder.x, builder.y, target.x, target.y) > 20.0:
                self._move_toward(builder, target.x, target.y, dt, multiplier=1.4)
            else:
                up.timer += dt
                if up.timer >= up.total:
                    self._convert_building(target, up.kind)
                    finished_up.append(up)
        for up in finished_up:
            if up in self.upgrades:
                self.upgrades.remove(up)

        shots: list[tuple[str, int, float, int, float, float, str]] = []
        for unit in self.units:
            if not unit.alive:
                continue
            unit.cooldown = max(0.0, unit.cooldown - dt)
            if unit.kind == "builder":
                continue
            target = self._targets.get(("unit", unit.uid))
            if target is not None:
                _, target_uid, tx, ty, _ = target
                stats = UNITS[unit.kind]
                if _dist(unit.x, unit.y, tx, ty) <= stats.attack_range:
                    if unit.cooldown <= 0.0:
                        shots.append((target[0], target_uid, stats.damage, unit.owner,
                                      stats.splash, stats.splash_radius, unit.kind))
                        unit.cooldown = stats.cooldown
                else:
                    if self._may_chase(unit, tx, ty):
                        self._move_toward(unit, tx, ty, dt)
            else:
                self._advance_to_waypoint(unit, dt)

        for building in self.buildings:
            if not building.alive or UNITS[building.kind].damage <= 0.0:
                continue
            building.cooldown = max(0.0, building.cooldown - dt)
            target = self._targets.get(("building", building.uid))
            if target is not None and building.cooldown <= 0.0:
                _, target_uid, tx, ty, _ = target
                stats = UNITS[building.kind]
                if _dist(building.x, building.y, tx, ty) <= stats.attack_range:
                    shots.append((target[0], target_uid, stats.damage, building.owner,
                                  stats.splash, stats.splash_radius, building.kind))
                    building.cooldown = stats.cooldown

        for kind, target_uid, amount, attacker, splash, radius, attacker_kind in shots:
            self._apply_shot(kind, target_uid, amount, attacker, splash, radius,
                             attacker_kind)

        self._reap()
        self._apply_repairs(dt)
        self._replace_builders(dt)
        self._check_end()

    def _apply_repairs(self, dt):
        """Repair bays heal one friendly target at a time; 2% max hp per second.

        The real game's repair bay only works on one unit at a time (user
        report 2026-12-03), so a bay picks the most-damaged target in range
        and heals that one this tick.
        """
        for bay in self.buildings:
            if not bay.alive or bay.kind != "repairbay":
                continue
            target = None
            worst = 0.0
            for unit in self.units:
                if (unit.alive and unit.owner == bay.owner
                        and _dist(bay.x, bay.y, unit.x, unit.y) <= REPAIR_RADIUS):
                    missing = UNITS[unit.kind].hp - unit.hp
                    if missing > worst:
                        worst, target = missing, unit
            for other in self.buildings:
                if (other.alive and other.owner == bay.owner
                        and other.uid != bay.uid
                        and _dist(bay.x, bay.y, other.x, other.y) <= REPAIR_RADIUS):
                    missing = UNITS[other.kind].hp - other.hp
                    if missing > worst:
                        worst, target = missing, other
            if target is None:
                continue
            cap = UNITS[target.kind].hp
            target.hp = min(cap, target.hp + cap * REPAIR_RATE * dt)

    def _replace_builders(self, dt):
        """Rebuild a lost builder at the base (the real AI always does this).

        Replacement is automatic because the macro action space has no
        "train builder" choice.  It only happens while at least one own
        building still stands, one builder at a time and never past the
        starting pair.
        """
        for owner in (0, 1):
            alive = sum(1 for unit in self.units
                        if unit.alive and unit.owner == owner
                        and unit.kind == "builder")
            has_building = any(b.alive and b.owner == owner
                               for b in self.buildings)
            if alive >= 2 or not has_building:
                self.builder_respawn[owner] = 0.0
                continue
            self.builder_respawn[owner] += dt
            if self.builder_respawn[owner] >= BUILDER_RESPAWN_S:
                bx, by = self.base[owner]
                self._spawn_unit(owner, "builder", bx, by + 46.0)
                self.builder_respawn[owner] = 0.0

    def _may_chase(self, unit, tx, ty):
        if unit.order == "attack":
            return True
        bx, by = self.base[unit.owner]
        return _dist(unit.x, unit.y, bx, by) < 260.0 and _dist(unit.x, unit.y, tx, ty) < 300.0

    def _advance_to_waypoint(self, unit, dt):
        if unit.order == "attack":
            tx, ty = self.base[1 - unit.owner]
        else:
            tx, ty = self.base[unit.owner]
        if _dist(unit.x, unit.y, tx, ty) > 40.0:
            self._move_toward(unit, tx, ty, dt)

    def _move_toward(self, unit, tx, ty, dt, multiplier=1.0):
        speed = UNITS[unit.kind].speed * multiplier
        d = _dist(unit.x, unit.y, tx, ty)
        if d < 1e-6:
            return
        step = min(speed * dt, d)
        unit.x += (tx - unit.x) / d * step
        unit.y += (ty - unit.y) / d * step

    def _refresh_targets(self):
        units = [u for u in self.units if u.alive]
        buildings = [b for b in self.buildings if b.alive]
        if not units and not buildings:
            self._targets = {}
            return
        upos = np.array([(u.x, u.y) for u in units], dtype=np.float32)
        uown = np.array([u.owner for u in units], dtype=np.int8)
        if not units:
            upos = np.empty((0, 2), dtype=np.float32)
            uown = np.empty((0,), dtype=np.int8)
        if buildings:
            bpos = np.array([(b.x, b.y) for b in buildings], dtype=np.float32)
            bown = np.array([b.owner for b in buildings], dtype=np.int8)
            pos = np.concatenate([upos, bpos], axis=0)
            own = np.concatenate([uown, bown])
        else:
            pos, own = upos, uown
        n = pos.shape[0]
        d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(axis=-1)
        enemy = own[None, :] != own[:, None]
        np.fill_diagonal(enemy, False)
        # Air can only be hit by anti-air weapons (ground-only hulls skip it).
        target_air = np.array([UNITS[u.kind].is_air for u in units]
                              + [False] * len(buildings))
        targets = {}
        for i, unit in enumerate(units):
            if unit.kind == "builder":
                continue
            stats = UNITS[unit.kind]
            if stats.damage <= 0.0:
                continue
            valid = enemy & ((target_air & stats.can_attack_air)
                             | (~target_air & stats.can_attack_ground))
            big = np.where(valid[i], d2[i], np.inf)
            nearest = int(big.argmin())
            nearest_d2 = big[nearest]
            sight = stats.sight
            if nearest_d2 > sight * sight or not np.isfinite(nearest_d2):
                continue
            entity = units[nearest] if nearest < len(units) else buildings[nearest - len(units)]
            kind = "unit" if nearest < len(units) else "building"
            targets[("unit", unit.uid)] = (kind, entity.uid, entity.x, entity.y, entity.owner)
        for k, building in enumerate(buildings):
            stats = UNITS[building.kind]
            if stats.damage <= 0.0:
                continue
            i = len(units) + k
            valid = enemy & ((target_air & stats.can_attack_air)
                             | (~target_air & stats.can_attack_ground))
            big = np.where(valid[i], d2[i], np.inf)
            nearest = int(big.argmin())
            nearest_d2 = big[nearest]
            if nearest_d2 > stats.sight * stats.sight or not np.isfinite(nearest_d2):
                continue
            entity = units[nearest] if nearest < len(units) else buildings[nearest - len(units)]
            kind = "unit" if nearest < len(units) else "building"
            targets[("building", building.uid)] = (kind, entity.uid, entity.x, entity.y,
                                                   entity.owner)
        self._targets = targets

    def _entity(self, kind, uid):
        pool = self.units if kind == "unit" else self.buildings
        for item in pool:
            if item.uid == uid and item.alive:
                return item
        return None

    def _apply_shot(self, kind, uid, amount, attacker, splash, radius,
                    attacker_kind=None):
        """Apply a projectile: direct damage plus optional area damage (artillery)."""
        target = self._entity(kind, uid)
        if target is None:
            return
        if splash <= 0.0:
            self._damage(kind, uid, amount, attacker)
            return
        ix, iy = target.x, target.y
        self._damage(kind, uid, amount, attacker)
        for unit in list(self.units):
            if (unit.alive and unit.owner != attacker and unit.uid != uid
                    and _dist(unit.x, unit.y, ix, iy) <= radius
                    and self._splash_hits(attacker_kind, unit.kind)):
                self._damage("unit", unit.uid, splash, attacker)
        for building in list(self.buildings):
            if (building.alive and building.owner != attacker and building.uid != uid
                    and _dist(building.x, building.y, ix, iy) <= radius
                    and self._splash_hits(attacker_kind, building.kind)):
                self._damage("building", building.uid, splash, attacker)

    @staticmethod
    def _splash_hits(attacker_kind, target_kind):
        # Ground-only splash (artillery) must not scratch aircraft.
        return attacker_kind is None or _can_attack(attacker_kind, target_kind)

    def _damage(self, kind, uid, amount, attacker):
        target = self._entity(kind, uid)
        if target is None:
            return
        target.hp -= amount
        if target.hp <= 0.0 and target.alive:
            target.alive = False
            value = UNITS[target.kind].price
            self.value_killed[attacker] += value
            self.value_lost[target.owner] += value
            if kind == "building" and target.pool >= 0:
                self.pools[target.pool] = None

    def _reap(self):
        self.units = [u for u in self.units if u.alive]
        self.buildings = [b for b in self.buildings if b.alive]
        alive_uid = {b.uid for b in self.buildings}
        self.upgrades = [up for up in self.upgrades if up.target_uid in alive_uid]

    def _check_end(self):
        if self.time >= self.max_time:
            self.done = True
            self.winner = None
            return
        alive0 = self._has_forces(0)
        alive1 = self._has_forces(1)
        if not alive0 or not alive1:
            self.done = True
            self.winner = None if alive0 == alive1 else (0 if alive0 else 1)

    def _has_forces(self, owner):
        """A player is alive while any of their units stands, buildings included.

        This mirrors the real game's defeat check (``game/n.e()``): a team is
        out only when no unit of it is alive, not when its buildings are gone
        while units remain.
        """
        if any(u.alive and u.owner == owner for u in self.units):
            return True
        if any(b.alive and b.owner == owner for b in self.buildings):
            return True
        if any(t.owner == owner for t in self.tasks):
            return True
        return False

    def _asset_value(self, owner):
        total = self.credits[owner]
        for unit in self.units:
            if unit.alive and unit.owner == owner:
                total += UNITS[unit.kind].price
        for building in self.buildings:
            if building.alive and building.owner == owner:
                total += UNITS[building.kind].price
                for kind in building.queue:
                    total += UNITS[kind].price
        for task in self.tasks:
            if task.owner == owner:
                total += UNITS[task.kind].price
        return total

    # ------------------------------------------------------------------ spawn
    def seed_builders(self, owner, count):
        """Spawn extra builders at ``owner``'s base.

        The macro action space has no "train builder" choice, so a stand-in for
        the real AI cannot grow its worker count.  The measured real AI had
        built 41 structures in 535 s on a map where one builder needs ~33 s per
        structure, which needs at least four workers.  Scripted opponents
        therefore seed their measured worker count here instead of being
        permanently limited to the starting pair.
        """
        bx, by = self.base[owner]
        for index in range(max(0, int(count))):
            self._spawn_unit(owner, "builder", bx - 34.0 + 17.0 * index,
                             by + 62.0)

    def _spawn_unit(self, owner, kind, x, y):
        self._uid += 1
        unit = Unit(self._uid, owner, kind, x, y, UNITS[kind].hp)
        unit.order = self.stance[owner] if kind != "builder" else "idle"
        self.units.append(unit)
        return unit

    def _add_building(self, owner, kind, x, y, pool):
        self._uid += 1
        building = Building(self._uid, owner, kind, x, y, UNITS[kind].hp, pool=pool)
        self.buildings.append(building)
        if pool >= 0:
            self.pools[pool] = owner
        return building

    def _convert_building(self, building, kind):
        old_max = UNITS[building.kind].hp
        new_max = UNITS[kind].hp
        building.kind = kind
        building.hp = min(new_max, building.hp + (new_max - old_max))

    def _unit_by_uid(self, uid):
        for unit in self.units:
            if unit.uid == uid and unit.alive:
                return unit
        return None

    def _building_by_uid(self, uid):
        for building in self.buildings:
            if building.uid == uid and building.alive:
                return building
        return None

    # ------------------------------------------------------------- observation
    def _sight_circles(self, player):
        """(x, y, radius) of everything that can see for ``player``."""
        circles = [(u.x, u.y, UNITS[u.kind].sight) for u in self.units
                   if u.alive and u.owner == player]
        circles += [(b.x, b.y, UNITS[b.kind].sight) for b in self.buildings
                    if b.alive and b.owner == player]
        return circles

    @staticmethod
    def _in_sight(circles, x, y):
        for ex, ey, radius in circles:
            if (x - ex) ** 2 + (y - ey) ** 2 <= radius * radius:
                return True
        return False

    def _observe_player(self, player, rich=False):
        if rich:
            return self._observe_rich_player(player)
        # The client (and this policy) only knows what its own units and
        # buildings can see.  Feeding omniscient enemy counts trained a policy
        # that read a hidden army as 0 and attacked on an empty map; the real
        # bot's observations are fog-limited too.
        circles = self._sight_circles(player)

        def counts(owner, visible_only=False):
            c = {kind: 0 for kind in BUILDING_KINDS}
            c.update({"builder": 0, "tank": 0, "artillery": 0})
            for u in self.units:
                if u.alive and u.owner == owner and u.kind in c:
                    if visible_only and not self._in_sight(circles, u.x, u.y):
                        continue
                    c[u.kind] += 1
            for b in self.buildings:
                if b.alive and b.owner == owner and b.kind in c:
                    if visible_only and not self._in_sight(circles, b.x, b.y):
                        continue
                    c[b.kind] += 1
            return c

        mine = counts(player)
        theirs = counts(1 - player, visible_only=True)
        scalars = np.array([
            self.credits[player] / 2000.0,
            self.time / self.max_time,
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
            self.value_killed[player] / 4000.0,
            self.value_lost[player] / 4000.0,
        ], dtype=np.float32)

        planes = np.zeros((5, GRID, GRID), dtype=np.float32)
        cell = WORLD / GRID

        def add(plane, x, y, value):
            gx = min(GRID - 1, max(0, int(x / cell)))
            gy = min(GRID - 1, max(0, int(y / cell)))
            planes[plane, gy, gx] += value

        for u in self.units:
            if not u.alive:
                continue
            if u.owner != player and not self._in_sight(circles, u.x, u.y):
                continue
            add(0 if u.owner == player else 1, u.x, u.y, 1.0)
        for b in self.buildings:
            if not b.alive:
                continue
            if b.owner != player and not self._in_sight(circles, b.x, b.y):
                continue
            add(2 if b.owner == player else 3, b.x, b.y, 2.0)
        for i, owner in enumerate(self.pools):
            if owner is None:
                add(4, self.pool_pos[i][0], self.pool_pos[i][1], 1.0)
        planes[0] = np.clip(planes[0] / 10.0, 0.0, 1.0)
        planes[1] = np.clip(planes[1] / 10.0, 0.0, 1.0)
        planes[2] = np.clip(planes[2] / 6.0, 0.0, 1.0)
        planes[3] = np.clip(planes[3] / 6.0, 0.0, 1.0)
        return {"scalars": scalars, "grid": planes}

    def _observe_rich_player(self, player):
        """Scalars padded to ``rl.real_bc.SCALARS`` + 7x8x8 planes.

        Coordinates are kept in world units internally; distances are scaled by
        WORLD (== map width in *cells* / 20) so the normalisation is identical
        to featurize's cell-space division by the map width.
        """
        circles = self._sight_circles(player)

        def visible(entity):
            return self._in_sight(circles, entity.x, entity.y)

        own_units = [u for u in self.units if u.alive and u.owner == player]
        own_builds = [b for b in self.buildings if b.alive and b.owner == player]
        enemy_units = [u for u in self.units
                       if u.alive and u.owner != player and visible(u)]
        enemy_builds = [b for b in self.buildings
                        if b.alive and b.owner != player and visible(b)]
        enemy_all = enemy_units + enemy_builds
        own_mobile = [u for u in own_units if u.kind != "builder"]
        enemy_mobile = [u for u in enemy_units if u.kind != "builder"]

        def counts(units, builds):
            c = {"builder": 0, "extractor": 0, "extractor2": 0,
                 "extractor3": 0, "factory": 0, "factory2": 0,
                 "turret": 0, "turret2": 0, "tank": 0, "artillery": 0,
                 "air": 0, "mobile": 0, "aa": 0, "hp": 0.0, "hp_max": 0.0,
                 "queue": 0, "income": 0.0}
            for u in units:
                stats = UNITS[u.kind]
                c["hp"] += max(0.0, u.hp)
                c["hp_max"] += stats.hp
                if u.kind == "builder":
                    c["builder"] += 1
                    continue
                c["mobile"] += 1
                if u.kind == "tank":
                    c["tank"] += 1
                elif u.kind == "artillery":
                    c["artillery"] += 1
                elif stats.is_air:
                    c["air"] += 1
                if stats.can_attack_air:
                    c["aa"] += 1
            for b in builds:
                stats = UNITS[b.kind]
                c["hp"] += max(0.0, b.hp)
                c["hp_max"] += stats.hp
                kind = b.kind
                if kind in ("extractor", "extractor2", "extractor3"):
                    c[kind] += 1
                    c["income"] += stats.income
                elif kind in ("factory", "factory2", "airfactory", "mechfactory"):
                    c["factory2" if kind == "factory2" else "factory"] += 1
                elif kind in ("turret", "turret2", "antiair"):
                    c["turret2" if kind == "turret2" else "turret"] += 1
                if kind != "repairbay":
                    c["queue"] += len(b.queue)
            return c

        mine = counts(own_units, own_builds)
        theirs = counts(enemy_units, enemy_builds)
        own_base = self.base[player]
        enemy_base = self.base[1 - player]
        own_points = [(u.x, u.y) for u in own_mobile]
        enemy_points = [(e.x, e.y) for e in enemy_all]

        def nearest(points, point):
            if not points or point is None:
                return None
            px, py = point
            return min(math.hypot(px - x, py - y) for x, y in points)

        if own_points:
            centroid = (sum(p[0] for p in own_points) / len(own_points),
                        sum(p[1] for p in own_points) / len(own_points))
        else:
            centroid = None

        def norm_distance(value):
            return 1.0 if value is None else min(1.0, float(value) / WORLD)

        enemy_reach = [(p, UNITS[u.kind].attack_range)
                       for u, p in zip(enemy_mobile,
                                       [(u.x, u.y) for u in enemy_mobile])]
        in_range = threatened = 0
        for unit in own_mobile:
            point = (unit.x, unit.y)
            reach = UNITS[unit.kind].attack_range
            if reach > 0.0 and any(_dist(point[0], point[1], ex, ey) <= reach
                                   for ex, ey in enemy_points):
                in_range += 1
            if any(reach_e > 0.0 and _dist(point[0], point[1], ex, ey) <= reach_e
                   for (ex, ey), reach_e in enemy_reach):
                threatened += 1
        own_unit_count = max(1, len(own_mobile))

        turret_range = 0.0
        for b in own_builds:
            if b.kind in ("turret", "turret2", "antiair"):
                turret_range = max(turret_range, UNITS[b.kind].attack_range)
        under_turrets = sum(
            1 for x, y in enemy_points
            if turret_range > 0.0
            and _dist(x, y, own_base[0], own_base[1]) <= turret_range)
        near_base = sum(
            1 for x, y in enemy_points
            if _dist(x, y, own_base[0], own_base[1]) <= NEAR_BASE_RADIUS)

        own_reach = max((UNITS[u.kind].attack_range for u in own_mobile),
                        default=0.0)
        enemy_max_reach = max((UNITS[u.kind].attack_range for u in enemy_mobile),
                              default=0.0)
        busy = ({t.builder for t in self.tasks}
                | {up.builder for up in self.upgrades})
        idle_builders = sum(1 for u in own_units
                            if u.kind == "builder" and u.uid not in busy)

        scalars = np.array([
            self.credits[player] / 2000.0,
            min(1.0, self.time / self.max_time),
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
            mine["mobile"] / 25.0,
            theirs["mobile"] / 25.0,
            mine["air"] / 6.0,
            theirs["air"] / 6.0,
            mine["aa"] / 6.0,
            theirs["aa"] / 6.0,
            (mine["hp"] / mine["hp_max"]) if mine["hp_max"] > 0 else 0.0,
            (theirs["hp"] / theirs["hp_max"]) if theirs["hp_max"] > 0 else 0.0,
            norm_distance(nearest(enemy_points, own_base)),
            norm_distance(nearest([centroid], own_base) if centroid else None),
            norm_distance(nearest([centroid], enemy_base) if centroid else None),
            in_range / own_unit_count,
            threatened / own_unit_count,
            under_turrets / 10.0,
            mine["queue"] / 10.0,
            idle_builders / 4.0,
            mine["income"] / 40.0,
            near_base / 10.0,
            min(1.0, own_reach / 300.0),
            min(1.0, enemy_max_reach / 300.0),
            max(-1.0, min(1.0, (own_reach - enemy_max_reach) / 300.0)),
        ], dtype=np.float32)
        # The simulator models fewer structures than the real game; pad the tail
        # so the shape matches ``rl.real_bc.SCALARS`` (the first 24 are shared).
        from .real_bc import SCALARS as _REAL_SCALARS
        if scalars.size < _REAL_SCALARS:
            scalars = np.concatenate([
                scalars, np.zeros(_REAL_SCALARS - scalars.size, dtype=np.float32)])

        planes = np.zeros((7, GRID, GRID), dtype=np.float32)
        cell = WORLD / GRID

        def add(plane, x, y, value):
            gx = min(GRID - 1, max(0, int(x / cell)))
            gy = min(GRID - 1, max(0, int(y / cell)))
            planes[plane, gy, gx] += value

        for unit in own_units:
            add(0, unit.x, unit.y, 1.0)
        for unit in enemy_units:
            add(1, unit.x, unit.y, 1.0)
        for b in own_builds:
            add(2, b.x, b.y, 2.0)
        for b in enemy_builds:
            add(3, b.x, b.y, 2.0)
        for i, owner in enumerate(self.pools):
            if owner is None:
                add(4, self.pool_pos[i][0], self.pool_pos[i][1], 1.0)
        planes[0] = np.clip(planes[0] / 10.0, 0.0, 1.0)
        planes[1] = np.clip(planes[1] / 10.0, 0.0, 1.0)
        planes[2] = np.clip(planes[2] / 6.0, 0.0, 1.0)
        planes[3] = np.clip(planes[3] / 6.0, 0.0, 1.0)

        def mark(plane, units):
            # Same "reach touches the cell centre" rule as real_bc.featurize.
            margin = 0.5 * (cell ** 2 + cell ** 2) ** 0.5
            for unit in units:
                reach = UNITS[unit.kind].attack_range
                if reach <= 0.0:
                    continue
                span = reach + margin
                gx0 = max(0, int((unit.x - span) / cell))
                gx1 = min(GRID - 1, int((unit.x + span) / cell))
                gy0 = max(0, int((unit.y - span) / cell))
                gy1 = min(GRID - 1, int((unit.y + span) / cell))
                for gy in range(gy0, gy1 + 1):
                    cy = (gy + 0.5) * cell
                    for gx in range(gx0, gx1 + 1):
                        cx = (gx + 0.5) * cell
                        if (cx - unit.x) ** 2 + (cy - unit.y) ** 2 <= span * span:
                            planes[plane, gy, gx] += 1.0

        mark(5, enemy_mobile)
        mark(6, own_mobile)
        planes[5] = np.clip(planes[5] / 3.0, 0.0, 1.0)
        planes[6] = np.clip(planes[6] / 3.0, 0.0, 1.0)
        return {"scalars": scalars, "grid": planes}
