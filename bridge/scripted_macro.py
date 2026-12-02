"""Scripted macro baselines for the real game.

The learned policy can be replaced by a hand-written macro loop with the same
``(econ, army)`` contract, so a real match can answer one question cleanly:
is a failure the *policy's* fault, or the translation/economy's?  ``swarm``
mirrors ``rl.baselines.SwarmAI``: two turrets, six extractors, five factories,
then mass and push at 40 units / 300 s.
"""

from __future__ import annotations

from dataclasses import dataclass

from rl.real_bc import classify_building, classify_unit

# The simulator's threat radius is 330 world units; a map cell is 20 world
# units, so the real-game equivalent is ~17 grid cells.
THREAT_CELLS = 17.0


def _counts(own):
    """(buildings, units) counts by class for typed unit observations."""
    buildings = {"extractor": 0, "factory": 0, "turret": 0, "airfactory": 0}
    units = {"builder": 0, "tank": 0, "artillery": 0, "air": 0, "scout": 0}
    for unit in own:
        if getattr(unit, "building", False):
            kind_name = getattr(unit, "type", "") or ""
            classified = classify_building(kind_name)
            if classified is None:
                continue
            base, _tier = classified
            if base in buildings:
                buildings[base] += 1
            if "airfactory" in kind_name.lower():
                buildings["airfactory"] += 1
            continue
        kind = classify_unit(getattr(unit, "type", ""))
        if kind in units:
            units[kind] += 1
        elif getattr(unit, "domain", "") == "air":
            # Air hull the classifier does not name still counts as air.
            units["air"] += 1
        elif getattr(unit, "domain", "") != "build":
            # Hover tanks and other combat hulls the classifier does not know
            # still count as army.
            units["tank"] += 1
    return buildings, units


def _extractor_tiers(own):
    """Tiers of finished own extractors (empty when there are none)."""
    tiers = []
    for unit in own:
        if not getattr(unit, "building", False):
            continue
        if float(getattr(unit, "progress", 1.0)) < 1.0:
            continue
        classified = classify_building(getattr(unit, "type", ""))
        if classified is not None and classified[0] == "extractor":
            tiers.append(classified[1])
    return tiers


def _command_center(own):
    for unit in own:
        if getattr(unit, "building", False) and "commandcenter" in \
                getattr(unit, "type", "").lower():
            return unit
    return None


@dataclass
class SwarmMacro:
    """Same shape as the training stand-in, tuned to the real economy.

    ``factories_wanted`` is 3, not the simulator's 5: on Dire_Straight only
    two pools are reachable, so income is ~45 credits/s, while one landFactory
    turns out a 350-credit tank in ~17 s (21 credits/s).  Three factories
    already spend the whole income; the two extra ones cost 2000 credits and
    sat idle (measured in 1v1t/1v1u, where 5000 credits of factories were up by
    180 s and the army stayed at ~10 units).
    """

    # Dire_Straight only has two pools inside the safe radius, so chasing the
    # simulator's six extractors made the macro ask for an extractor every
    # decision and (with turrets excluded from fallback) it never built a
    # third turret: 1v1x ended with two base turrets, 12 combat units and a
    # destroyed extractor at 180 s.  Three reachable pools (two near, one
    # contested centre pool) and a forward turret at the choke are the real
    # targets.
    extractors_wanted: int = 3
    factories_wanted: int = 3
    turrets_wanted: int = 6
    forward_min_army: int = 8
    attack_delay: float = 300.0
    units_wanted: int = 40
    name: str = "swarm"

    def act(self, obs, map_data=None, free_extractor_sites=None):
        own = tuple(getattr(obs, "own", None) or ())
        enemies = tuple(getattr(obs, "enemies", None) or ())
        buildings, units = _counts(own)
        army = units["tank"] + units["artillery"]
        credits = float(getattr(obs, "funds", 0.0) or 0.0)
        game_s = float(getattr(obs, "game_s", 0.0) or 0.0)

        tiers = _extractor_tiers(own)
        lowest_tier = min(tiers) if tiers else 0
        # Humans in the 10-player replay upgrade the first extractor at
        # 0:36-1:14 (T2 then T3) while still expanding; our earlier macro
        # waited for 1800 idle credits and lost the income race 2 pools vs 5.
        next_upgrade_cost = {1: 1400, 2: 4000}.get(lowest_tier)

        # ``free_extractor_sites`` comes from the translation layer, which
        # knows the map: when no pool is actually buildable (all taken or too
        # far), asking for an extractor every decision just starves the
        # upgrade rules (1v1zo: econ=1 on 1466 of 2258 ticks, one upgrade in
        # 604 s).  None means "unknown" (tests, older callers) and keeps the
        # old behaviour.
        can_expand = free_extractor_sites is None or free_extractor_sites > 0

        econ = 0
        if can_expand and buildings["extractor"] < 2:
            econ = 1
        elif (can_expand and buildings["extractor"] < self.extractors_wanted
              and game_s < 150.0):
            # Early, quiet half-map: take the contested centre pool (user
            # rule).  After that the AI owns it and every builder sent there
            # died (1v1za: a builder died at the 39-cell pool every ~20 s from
            # 190 s on), so stop chasing it and spend on defence instead.
            econ = 1
        elif (buildings["airfactory"] == 0 and credits >= 1000
              and buildings["turret"] >= 1):
            # Observed AI (1v1zt): air factory at 121 s, helicopters at 110 s.
            # The start bankroll is 4000 credits, so the air factory fits right
            # after the first turret instead of waiting for 1200 idle credits
            # that production never leaves behind.  It goes before the
            # extractor upgrade: air is a capability the ground army cannot
            # buy at any price.
            econ = 7
        elif buildings["factory"] < 2:
            # Production before upgrades.  1v1zd opened with T2 at 0:19 and
            # 0:47 (2800 credits) and had its first combat unit at 1:15 while
            # the AI already fielded 25+ units at 2:20; the human replay's
            # early upgrade works in 20-minute games, not in a 7-minute
            # skirmish against a cheating AI.
            econ = 2
        elif (next_upgrade_cost is not None
              and (credits >= next_upgrade_cost
                   # Bank toward a T2 once one turret is up: 1v1zt hit 1400
                   # credits once at 73 s, spent everything on units after
                   # that and upgraded a single extractor in 573 s.  The
                   # planner pauses production from 60% of the price, so the
                   # upgrade actually lands.
                   or (next_upgrade_cost == 1400 and credits >= 840
                       and buildings["turret"] >= 1))):
            econ = 4
        elif buildings["factory"] < self.factories_wanted:
            econ = 2
        elif buildings["turret"] < 1 and game_s >= 90.0:
            econ = 3
        elif buildings["turret"] < 3 and game_s < 240.0:
            # The AI's first push hits the 39/51-cell pools at ~105 s and took
            # both in 1v1ze while only the base AA turret existed.  Two more
            # turrets (the planner puts them at the forward extractors) trade
            # with that push instead of losing the pools for good.
            # No ``extractor >= 3`` gate: losing the contested pool used to
            # switch this rule off exactly when the defence was needed most
            # (1v1zk sat on two turrets from 180 s to the end).
            econ = 3
        elif (army >= self.forward_min_army and buildings["turret"] < 4
              and game_s < 300.0):
            # With an army up, the next two turrets are the choke turret
            # beside the 39-cell extractor and the creep turret on the
            # contested centre pool; both are gated on army in the planner.
            econ = 3
        elif credits >= 1800 and buildings["extractor"] >= 2:
            # Money with nothing left to build: upgrade the extractors
            # (T1 -> T2 is +4 credits/s each) instead of hoarding it.  The
            # measured hoards were 3-8k while nothing was upgrading.
            econ = 4
        elif buildings["turret"] < self.turrets_wanted:
            econ = 3
        elif credits >= 1200:
            econ = 5
        elif credits >= 2600:
            econ = 6

        army_choice = 0
        if buildings["factory"] >= 1:
            # Real-game numbers: c_artillery is $900, 140 hp, 80 splash damage
            # in a 45-unit radius every 8 s, at range 290; a c_tank is $350,
            # 210 hp, 25 damage every 2.5 s, at range 130.  Enemy pushes are
            # clumped hover tanks, so one salvo kills a group - keep the mix
            # at ~1:1 instead of the simulator's ~1:3 (the AI's own army was
            # ~1/10 artillery but it also outnumbers us 5:1).
            army_choice = 2 if units["artillery"] < units["tank"] else 1
            if units["scout"] < 1 and game_s < 90.0:
                # Every human in the replay trains 2-5 scouts in the first
                # minutes; without vision the planner fights in fog.
                army_choice = 6
            elif buildings["airfactory"] and units["air"] < 6:
                # Coordinated air + ground: army 5 trains air from the air
                # factory and tanks from the land factories in one decision.
                army_choice = 5
        if self._threatened(own, enemies):
            army_choice = 4
        elif army >= self.units_wanted and game_s >= self.attack_delay:
            army_choice = 3
        return int(econ), int(army_choice)

    @staticmethod
    def _threatened(own, enemies):
        """True when an enemy is near the base or the forward economy post.

        The second pool is 39 cells out, so a threat check that only watched
        the command centre let the AI destroy that extractor at 180-205 s
        while the whole army sat at home (1v1w/1v1x).  Watching the farthest
        forward structure as well makes the army actually defend the choke.
        """
        centre = _command_center(own)
        if centre is None:
            return False
        posts = [(centre.point.x, centre.point.y)]
        best = None
        for unit in own:
            if not getattr(unit, "building", False):
                continue
            kind = classify_building(getattr(unit, "type", ""))
            if kind is None or kind[0] not in ("extractor", "turret"):
                continue
            point = getattr(unit, "point", None)
            if point is None:
                continue
            distance = ((point.x - centre.point.x) ** 2
                        + (point.y - centre.point.y) ** 2) ** 0.5
            if distance > 20.0 and (best is None or distance > best[0]):
                best = (distance, (point.x, point.y))
        if best is not None:
            posts.append(best[1])
        limit = THREAT_CELLS ** 2
        for unit in enemies:
            if getattr(unit, "building", False):
                continue
            if getattr(unit, "domain", "") == "build":
                continue
            for px, py in posts:
                dx = unit.point.x - px
                dy = unit.point.y - py
                if dx * dx + dy * dy <= limit:
                    return True
        return False


MAKERS = {"swarm": SwarmMacro}


def make_scripted(name: str):
    try:
        return MAKERS[name]()
    except KeyError:
        raise ValueError(f"unknown scripted policy: {name!r}") from None
