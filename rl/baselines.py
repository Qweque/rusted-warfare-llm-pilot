"""Scripted opponents and the reference policy reconstructed from the game AI.

All policies implement ``act(env, owner) -> (econ, army)`` with the encoding of
``sim.RtsEnv``:

    econ 0 none | 1 extractor | 2 factory | 3 turret
         4 upgrade extractor | 5 upgrade factory | 6 upgrade turret
    army 0 none | 1 tank | 2 artillery | 3 attack | 4 defend
"""

import random

from .stats import BUILDING_KINDS


class RandomPolicy:
    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def act(self, env, owner):
        return self.rng.randrange(7), self.rng.randrange(5)


def counts(env, owner):
    units = {"fabricator": 0, "tank": 0, "artillery": 0}
    buildings = {kind: 0 for kind in BUILDING_KINDS}
    for u in env.units:
        if u.alive and u.owner == owner and u.kind in units:
            units[u.kind] += 1
    for b in env.buildings:
        if b.alive and b.owner == owner and b.kind in buildings:
            buildings[b.kind] += 1
    return units, buildings


def _extractors(b):
    return b["extractor"] + b["extractor2"] + b["extractor3"]


def _factories(b):
    return b["factory"] + b["factory2"]


def _turrets(b):
    return b["turret"] + b["turret2"]


class RushPolicy:
    """Minimal economy, constant tanks, attack once the army is big enough."""

    def __init__(self, attack_at=8):
        self.attack_at = attack_at

    def act(self, env, owner):
        units, b = counts(env, owner)
        if _factories(b) < 2:
            econ = 2
        elif _extractors(b) < 3:
            econ = 1
        else:
            econ = 0
        army = 0
        if _factories(b) >= 1:
            army = 1
        if units["tank"] >= self.attack_at:
            army = 3
        return econ, army


class EcoPolicy:
    """Greedy economy, upgrade extractors, a couple of turrets, then a push."""

    def __init__(self, attack_at=12):
        self.attack_at = attack_at

    def act(self, env, owner):
        units, b = counts(env, owner)
        if (env.credits[owner] >= 1400 and _extractors(b) >= 3 and any(
                x.alive and x.owner == owner and x.kind in ("extractor", "extractor2")
                for x in env.buildings)):
            econ = 4  # expand first, then upgrade when the good pools are taken
        elif _extractors(b) < 4:
            econ = 1
        elif _factories(b) < 3:
            econ = 2
        elif _turrets(b) < 2:
            econ = 3
        else:
            econ = 0
        if _factories(b) >= 1 and units["tank"] + units["artillery"] < self.attack_at:
            army = 1 if units["artillery"] < 2 else 2
        elif units["tank"] + units["artillery"] >= self.attack_at:
            army = 3
        else:
            army = 4
        return econ, army


class TurtlePolicy:
    """Turrets and a defensive army; attacks only when very strong."""

    def __init__(self, attack_at=20):
        self.attack_at = attack_at

    def act(self, env, owner):
        units, b = counts(env, owner)
        if _turrets(b) < 4:
            econ = 3
        elif _extractors(b) < 3:
            econ = 1
        elif _factories(b) < 2:
            econ = 2
        else:
            econ = 6 if env.credits[owner] >= 1200 else 0
        if units["tank"] + units["artillery"] >= self.attack_at:
            return econ, 3
        return econ, 2 if _factories(b) >= 1 else 4


class BuiltinAIReference:
    """Reconstruction of the built-in AI's macro loop.

    The real AI class (``com.corrodinggames.rts.game.a.a``) exposes these state
    fields in its debug output: ``Builders``, ``Idle Builders``, ``State``,
    ``Turtling``, ``UnitsWanted``, ``allowedUnits``, ``StagingForAttack``,
    ``StagingTargetFound``, ``StagingTimer``, ``AttackDelay``,
    ``buildBuildingDelay``, ``extractorUnits``, ``buildingUnits``,
    ``builderUnits`` and ``buildingFactoriesForBuilders``.  The loop below keeps
    that shape: count builders / extractors / factories / army, keep a target
    number of builders, expand extractors, upgrade them when rich, build a
    factory and defend with turrets while turtling, stage units and attack
    after a delay.

    It is a *reconstruction* (the obfuscated bytecode logic was not decompiled),
    used both as a training opponent and as the behaviour-cloning teacher.
    """

    # Extra builders seeded for a scripted stand-in.  The simulator cannot
    # train builders through the macro actions, so this is the only way to
    # reproduce a real AI's worker count (see ``RtsEnv.seed_builders``).
    extra_builders = 0

    def __init__(self, difficulty=3):
        self.difficulty = difficulty
        # Impossible-ish thresholds: more builders, faster expansion, earlier push.
        self.builders_wanted = 3
        # Four pools sit near each base; past that, extractor upgrades are the
        # only way to grow income (exactly like a real map with limited wells).
        self.extractors_wanted = 3
        self.factories_wanted = 2
        self.turrets_wanted = 2 if difficulty >= 2 else 1
        self.attack_delay = max(90.0, 180.0 - 30.0 * difficulty)
        self.units_wanted = 8 + 2 * difficulty
        self.turtling = False
        self._decided = False

    def setup(self, env, owner):
        """Give a scripted stand-in the worker count the real AI runs.

        Called once per episode right after ``env.reset()``.
        """
        if self.extra_builders:
            env.seed_builders(owner, self.extra_builders)

    def act(self, env, owner):
        units, b = counts(env, owner)
        army = units["tank"] + units["artillery"]
        threat = self._threatened(env, owner)

        econ = 0
        saving = False
        if _extractors(b) < self.extractors_wanted:
            econ = 1
        elif self._can_upgrade(env, owner):
            if env.credits[owner] >= 1400:
                econ = 4  # upgrade the money building
            else:
                saving = True  # hold purchases and save for the upgrade
        elif _factories(b) < self.factories_wanted:
            econ = 2
        elif _turrets(b) < self.turrets_wanted + (2 if threat else 0):
            econ = 3
        elif _turrets(b) >= 2 and env.credits[owner] >= 1000:
            econ = 6  # turret T2
        elif env.credits[owner] >= 5000:
            econ = 5  # factory T2

        army_choice = 0
        if _factories(b) >= 1 and not saving:
            # allowedUnits mix: mostly tanks, some artillery.
            army_choice = 2 if units["artillery"] * 3 < army else 1
        if threat and army < self.units_wanted // 2:
            army_choice = 4  # defend
        elif army >= self.units_wanted and env.time >= self.attack_delay:
            army_choice = 3  # readyToMoveOut
        elif army < self.units_wanted and not saving:
            army_choice = army_choice or 4
        return econ, army_choice

    @staticmethod
    def _threatened(env, owner):
        bx, by = env.base[owner]
        for u in env.units:
            if u.alive and u.owner != owner and u.kind != "builder":
                if (u.x - bx) ** 2 + (u.y - by) ** 2 < 330.0 ** 2:
                    return True
        return False

    @staticmethod
    def _can_upgrade(env, owner):
        # Demonstrate one T2 money-building upgrade, then go back to normal
        # production instead of sinking the whole match into upgrades.
        if any(x.alive and x.owner == owner and x.kind == "extractor2"
               for x in env.buildings):
            return False
        return any(x.alive and x.owner == owner and x.kind == "extractor"
                   for x in env.buildings)


class SwarmAI(BuiltinAIReference):
    """Opponent modelled on what a real 1v1 Impossible AI actually fields.

    A measured real match on the six-pool ``Dire_Straight`` map ended with the
    AI holding ~40 buildings and ~100+ units, while ``BuiltinAIReference`` caps
    out at 3 extractors, 2 factories and 14 units.  A policy that spams
    turrets can beat the small reference in the simulator and then collapses
    in the real game, so this variant expands harder, upgrades the economy
    once the pools are taken and only pushes with a large army.

    With the measured economy (4000 start, ~29/s base income) and this budget
    the stand-in fields ~60 tanks by 590 s, which is the same *value* the real
    AI puts on the field (its ~125 units are cheaper hulls).
    """

    # The measured real AI had built 41 structures by 535 s, which needs more
    # than the starting pair; four extra workers reproduce that build-out rate.
    extra_builders = 4

    def __init__(self, difficulty=3):
        super().__init__(difficulty)
        self.extractors_wanted = 6
        self.factories_wanted = 5
        self.turrets_wanted = 3
        self.attack_delay = 300.0
        self.units_wanted = 40

    def act(self, env, owner):
        units, b = counts(env, owner)
        army = units["tank"] + units["artillery"]
        threat = self._threatened(env, owner)
        extracts = _extractors(b)
        factories = _factories(b)
        turrets = _turrets(b)

        # Two turrets first: without them the reference dies to the learner's
        # early push and never reaches the big late game seen in the real AI.
        econ = 0
        if turrets < 2:
            econ = 3
        elif extracts < self.extractors_wanted:
            econ = 1
        elif factories < self.factories_wanted:
            econ = 2
        elif turrets < self.turrets_wanted:
            econ = 3
        elif env.credits[owner] >= 2600:
            econ = 4  # upgrade an extractor; income is the only way past the pools
        elif env.credits[owner] >= 1200 and factories >= 2:
            econ = 2

        army_choice = 0
        if factories >= 1:
            army_choice = 2 if units["artillery"] * 3 < army else 1
        if threat:
            army_choice = 4
        elif army >= self.units_wanted and env.time >= self.attack_delay:
            army_choice = 3
        return econ, army_choice
