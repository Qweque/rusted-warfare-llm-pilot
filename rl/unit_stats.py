"""Real unit statistics from the game's own ``assets/units/**/*.ini``.

The policy used to know only the coarse class of each unit (tank, artillery,
...).  That is not enough to decide where a unit should stand: artillery
outranges a tank by 160 world units and an anti-air turret covers 250, so the
same position is safe for one hull and lethal for another.

The ini files are plain text (``[core]`` has ``name``/``price``/``maxHp``,
``[attack]`` has ``maxAttackRange``/``canAttackFlyingUnits``), so the table is
read once and cached.  A small built-in table covers the units the game keeps
compiled inside ``game-lib.jar`` (the factories, the basic builder, the air
hulls) and is used when the game directory is not present (tests, CI).

Distances in unit positions are map cells; ``maxAttackRange`` is in world
units, and one cell is 20 world units (measured: 990 world units = 49.5 cells).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

WORLD_UNITS_PER_CELL = 20.0

DEFAULT_ASSETS = Path("D:/SteamLibrary/steamapps/common/Rusted Warfare/assets/units")
_CANDIDATES = (
    Path("D:/SteamLibrary/steamapps/common/Rusted Warfare/assets/units"),
    Path("C:/Program Files (x86)/Steam/steamapps/common/Rusted Warfare/assets/units"),
)


@dataclass(frozen=True)
class UnitStats:
    price: float = 0.0
    hp: float = 0.0
    attack_range: float = 0.0
    can_attack_air: bool = False
    can_attack_land: bool = True


# Values read from the installed game on 2026-11-29 (assets/units/**/*.ini).
# Only what the featurizer needs: range, air capability, hp and price.
_BUILTIN = {
    # mobile ground
    "builder": UnitStats(price=150, hp=170, attack_range=0, can_attack_air=False),
    "fabricatort1": UnitStats(price=2200, hp=500, attack_range=0, can_attack_air=False),
    "c_tank": UnitStats(price=350, hp=210, attack_range=130, can_attack_air=False),
    "custom_tank": UnitStats(price=350, hp=210, attack_range=130, can_attack_air=False),
    "c_artillery": UnitStats(price=900, hp=140, attack_range=290, can_attack_air=False),
    "heavyartillery": UnitStats(price=3100, hp=600, attack_range=310, can_attack_air=False),
    "c_lasertank": UnitStats(price=1600, hp=400, attack_range=190, can_attack_air=True),
    "c_mammothtank": UnitStats(price=3900, hp=2600, attack_range=190, can_attack_air=False),
    "plasmattank": UnitStats(price=1000, hp=220, attack_range=165, can_attack_air=False),
    "missiletank": UnitStats(price=2500, hp=1100, attack_range=340, can_attack_air=True),
    "scout": UnitStats(price=700, hp=350, attack_range=110, can_attack_air=True),
    "mechgun": UnitStats(price=600, hp=500, attack_range=130, can_attack_air=False),
    "mechmissile": UnitStats(price=900, hp=500, attack_range=190, can_attack_air=True),
    "mechartillery": UnitStats(price=1400, hp=500, attack_range=290, can_attack_air=False),
    "mechminigun": UnitStats(price=5000, hp=600, attack_range=210, can_attack_air=False),
    "mechlaser": UnitStats(price=7000, hp=1200, attack_range=310, can_attack_air=True),
    "combatengineer": UnitStats(price=3500, hp=1000, attack_range=170, can_attack_air=False),
    # air (can_attack_land: interceptors and drones cannot hit ground units)
    "c_helicopter": UnitStats(price=700, hp=150, attack_range=130,
                              can_attack_air=True, can_attack_land=True),
    "c_interceptor": UnitStats(price=600, hp=250, attack_range=170,
                               can_attack_air=True, can_attack_land=False),
    "heavyinterceptor": UnitStats(price=1200, hp=150, attack_range=170,
                                  can_attack_air=True, can_attack_land=False),
    "lightgunship": UnitStats(price=250, hp=50, attack_range=120,
                              can_attack_air=False, can_attack_land=True),
    "gunship": UnitStats(price=700, hp=200, attack_range=130,
                         can_attack_air=False, can_attack_land=True),
    "bomber": UnitStats(price=4000, hp=3000, attack_range=45,
                        can_attack_air=False, can_attack_land=True),
    "dropship": UnitStats(price=2000, hp=600, attack_range=0,
                          can_attack_air=False, can_attack_land=False),
    "c_amphibiousjet": UnitStats(price=1800, hp=530, attack_range=170,
                                 can_attack_air=True, can_attack_land=True),
    "amphibiousjet": UnitStats(price=1800, hp=530, attack_range=170,
                               can_attack_air=True, can_attack_land=True),
    "firebee": UnitStats(price=12000, hp=4900, attack_range=210,
                         can_attack_air=True, can_attack_land=True),
    "aabeamgunship": UnitStats(price=6000, hp=2500, attack_range=280,
                               can_attack_air=True, can_attack_land=True),
    "missileairship": UnitStats(price=3900, hp=1000, attack_range=180,
                                can_attack_air=True, can_attack_land=True),
    "experimentalgunship": UnitStats(price=140000, hp=8000, attack_range=320,
                                     can_attack_air=True, can_attack_land=True),
    "experimentaldropship": UnitStats(price=30000, hp=8000, attack_range=210,
                                      can_attack_air=True, can_attack_land=False),
    "spydrone": UnitStats(price=1500, hp=1500, attack_range=0,
                          can_attack_air=False, can_attack_land=False),
    # static defences
    "c_turret_t1": UnitStats(price=500, hp=700, attack_range=165, can_attack_air=False),
    "c_antiairturret": UnitStats(price=600, hp=800, attack_range=250, can_attack_air=True),
    "c_antiairturrett2": UnitStats(price=1800, hp=1400, attack_range=320,
                                   can_attack_air=True),
    "c_antiairturrett3": UnitStats(price=12800, hp=3900, attack_range=400,
                                   can_attack_air=True),
    "antiairturretflak": UnitStats(price=4600, hp=2200, attack_range=200,
                                   can_attack_air=True),
    "c_turret_t2_gun": UnitStats(price=1500, hp=1100, attack_range=185,
                                 can_attack_air=False),
    "c_turret_t2_flame": UnitStats(price=1200, hp=1600, attack_range=155,
                                   can_attack_air=False),
    "c_turret_t3_gun": UnitStats(price=12500, hp=3900, attack_range=320,
                                 can_attack_air=False),
    # economy (no weapon)
    "extractort1": UnitStats(price=700, hp=800, attack_range=0, can_attack_air=False),
    "extractort2": UnitStats(price=2100, hp=1000, attack_range=0, can_attack_air=False),
    "extractort3": UnitStats(price=6100, hp=2000, attack_range=0, can_attack_air=False),
    "landfactory": UnitStats(price=1000, hp=2000, attack_range=0, can_attack_air=False),
    "mechfactory": UnitStats(price=1000, hp=1800, attack_range=0, can_attack_air=False),
    "mechfactoryt2": UnitStats(price=5000, hp=3100, attack_range=0, can_attack_air=False),
    "airfactory": UnitStats(price=1200, hp=1800, attack_range=0, can_attack_air=False),
    # Repair bay (no ini on this install; help_unitstats.rml: $1500 / 1000 hp,
    # 3x3).  Unarmed but counted as a building so nothing routes hulls at it
    # as if it were a target.
    "repairbay": UnitStats(price=1500, hp=1000, attack_range=0,
                           can_attack_air=False, can_attack_land=False),
}

_AIR_WORDS = ("helicopter", "interceptor", "gunship", "airship", "bomber",
              "dropship", "jet", "firebee", "amphibiousjet")

# Mobile units whose name is unknown still shoot; a mid-range ground unit is
# the least wrong assumption for "how far can it reach".
UNKNOWN_MOBILE_RANGE = 130.0

_TABLE: dict[str, UnitStats] | None = None
_TABLE_SOURCE = "builtin"


def _assets_dir() -> Path | None:
    env = os.environ.get("RW_UNIT_ASSETS")
    candidates = ([Path(env)] if env else []) + list(_CANDIDATES)
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def _parse_ini(path: Path):
    name = None
    price = hp = attack_range = None
    can_air = False
    can_land = True
    section = ""
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        text = line.strip()
        if text.startswith("[") and text.endswith("]"):
            section = text[1:-1].strip().lower()
            continue
        match = re.match(r"([A-Za-z0-9_]+)\s*:\s*(.*)", text)
        if match is None:
            continue
        key, value = match.group(1), match.group(2).strip()
        if section == "core":
            if key == "name":
                name = value.strip()
            elif key == "price":
                price = _number(value)
            elif key == "maxHp":
                hp = _number(value)
        elif section == "attack":
            if key == "maxAttackRange":
                attack_range = _number(value)
            elif key == "canAttackFlyingUnits":
                can_air = value.strip().lower() == "true"
            elif key == "canAttackLandUnits":
                can_land = value.strip().lower() == "true"
    return name, price, hp, attack_range, can_air, can_land


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _load():
    global _TABLE, _TABLE_SOURCE
    if _TABLE is not None:
        return _TABLE
    table = dict(_BUILTIN)
    root = _assets_dir()
    if root is not None:
        for path in root.glob("**/*.ini"):
            name, price, hp, attack_range, can_air, can_land = _parse_ini(path)
            if not name:
                continue
            table[name.lower()] = UnitStats(
                price=price or 0.0, hp=hp or 0.0,
                attack_range=attack_range or 0.0, can_attack_air=can_air,
                can_attack_land=can_land)
        _TABLE_SOURCE = str(root)
    _TABLE = table
    return table


def table_source() -> str:
    _load()
    return _TABLE_SOURCE


def lookup(kind) -> UnitStats | None:
    """Stats for one unit type string (``None`` when the type is unknown)."""
    table = _load()
    key = str(kind or "").strip().lower()
    if not key:
        return None
    stats = table.get(key)
    if stats is not None:
        return stats
    # Snapshots use a few aliases: ``c_amphibiousJet`` vs ``amphibiousJet``,
    # extractor tiers with suffixes (``extractorT3_reinforced``).
    for candidate in (key[2:] if key.startswith("c_") else "c_" + key,
                      key.split("_")[0]):
        stats = table.get(candidate)
        if stats is not None:
            return stats
    return None


def is_air(kind, movement: str | None = None) -> bool:
    """True for flying hulls; the snapshot's own ``movement`` wins."""
    if movement:
        return str(movement).upper() == "AIR"
    low = str(kind or "").lower()
    return any(word in low for word in _AIR_WORDS)


def attack_range(kind, movement: str | None = None,
                 default: float | None = None) -> float:
    """Weapon reach in world units (``0`` for unarmed or building types)."""
    stats = lookup(kind) if kind else None
    if stats is not None:
        return float(stats.attack_range)
    if default is not None:
        return float(default)
    return UNKNOWN_MOBILE_RANGE if not movement or str(movement).upper() != "BUILD" else 0.0


def can_attack_air(kind) -> bool:
    stats = lookup(kind) if kind else None
    if stats is not None:
        return bool(stats.can_attack_air)
    low = str(kind or "").lower()
    return any(word in low for word in ("antiair", "aa", "missile", "interceptor"))


def can_attack_land(kind) -> bool:
    """Whether an air hull can actually damage ground units.

    Interceptors and spy drones cannot.  Unknown hulls default to True so the
    movement layer treats them as dangerous instead of walking tanks under them.
    """
    stats = lookup(kind) if kind else None
    if stats is not None:
        return bool(stats.can_attack_land)
    return True


def reach_cells(attack_range_world: float) -> float:
    """Convert a world-unit range to map cells."""
    return max(0.0, float(attack_range_world)) / WORLD_UNITS_PER_CELL


def max_range(units) -> float:
    """The longest weapon reach among ``units`` (world units)."""
    best = 0.0
    for unit in units:
        if isinstance(unit, dict):
            if unit.get("building"):
                continue
            kind = unit.get("type", "")
            movement = unit.get("movement")
        else:
            if getattr(unit, "building", False):
                continue
            kind = getattr(unit, "type", "")
            movement = getattr(unit, "movement", None)
        best = max(best, attack_range(kind, movement))
    return best
