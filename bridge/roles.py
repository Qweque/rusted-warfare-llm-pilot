"""Macro-strategy helpers: unit roles, army composition, and turret variant choice.

Pure standard library; no project imports.
"""

from __future__ import annotations

import math

GROUND_ROLES = (
    "line",
    "artillery",
    "aa",
    "mech_line",
    "mech_aa",
    "mech_artillery",
)

AA_LADDER = (
    "c_antiairturret",
    "c_antiairturrett2",
    "antiairturretflak",
    "c_antiairturrett3",
)

GROUND_LADDER = (
    "c_turret_t1",
    "c_turret_t2_flame",
    "c_turret_t2_gun",
    "c_turret_t1_artillery",
    "c_turret_t1_lightning",
)

_AIR_GROUND_TOKENS = ("helicopter", "gunship", "bomber", "airship", "jet", "firebee")
_NAVAL_TOKENS = ("ship", "boat", "naval", "sub")
_LINE_TOKENS = ("tank", "hover", "walker", "raider", "buggy", "bike")


def unit_role(kind: str) -> str:
    """Classify a lowercase-ish unit type name into a combat role."""
    name = str(kind or "").strip().lower()
    if not name:
        return "other"
    if "builder" in name or "engineer" in name:
        return "builder"
    # mechArtillery must win over the generic artillery check below.
    if "mechartillery" in name:
        return "mech_artillery"
    if "mechgun" in name:
        return "mech_line"
    if "dropship" in name or "transport" in name:
        return "air_transport"
    if "interceptor" in name:
        return "air_air"
    if "antiair" in name:
        return "aa"
    if "scout" in name or "mechmissile" in name:
        return "aa"
    if any(token in name for token in _AIR_GROUND_TOKENS):
        return "air_ground"
    if "artillery" in name:
        return "artillery"
    # Naval check must come after the air checks: gunship/airship/dropship contain "ship".
    if any(token in name for token in _NAVAL_TOKENS):
        return "naval"
    if any(token in name for token in _LINE_TOKENS):
        return "line"
    return "other"


def army_role_counts(kinds) -> dict[str, int]:
    """Count an iterable of unit type names by role."""
    counts: dict[str, int] = {}
    for kind in kinds:
        role = unit_role(kind)
        counts[role] = counts.get(role, 0) + 1
    return counts


def next_ground_role(
    counts: dict[str, int],
    *,
    game_s: float,
    air_threat: bool,
    enemy_air: int,
    advanced: bool,
) -> str:
    """Pick the next ground/mech production role to keep a mixed army."""
    aa_count = counts.get("aa", 0) + counts.get("mech_aa", 0)
    aa_target = max(1, math.ceil(enemy_air / 2)) if air_threat else 0
    if air_threat and aa_count < aa_target:
        return "aa"

    line_count = counts.get("line", 0)
    artillery_count = counts.get("artillery", 0)
    artillery_target = max(1, line_count // 4)
    if artillery_count < artillery_target:
        return "artillery"

    ground_total = sum(counts.get(role, 0) for role in GROUND_ROLES)
    mech_total = (
        counts.get("mech_line", 0)
        + counts.get("mech_aa", 0)
        + counts.get("mech_artillery", 0)
    )
    mech_target = max(1, ground_total // 3)
    if advanced and game_s >= 300 and mech_total < mech_target:
        mech_line = counts.get("mech_line", 0)
        mech_artillery = counts.get("mech_artillery", 0)
        mech_aa = counts.get("mech_aa", 0)
        if air_threat and mech_aa < aa_target:
            return "mech_aa"
        if mech_line == 0:
            return "mech_line"
        if mech_artillery * 4 < mech_line:
            return "mech_artillery"
        return "mech_line"

    return "line"


def next_air_role(
    counts: dict[str, int],
    *,
    enemy_air: int,
    enemy_ground: int,
    game_s: float,
) -> str:
    """Pick the next air-factory role: enough air cover first, then ground attack."""
    air_air = counts.get("air_air", 0)
    air_ground = counts.get("air_ground", 0)
    air_transport = counts.get("air_transport", 0)

    air_target = max(1, math.ceil(enemy_air / 2)) if enemy_air > 0 else 0
    if enemy_air > 0 and air_air < air_target:
        return "air_air"

    if air_ground < air_air * 2 or enemy_ground > 0:
        return "air_ground"

    # Late game: cross-water demand cannot be judged here, so skip transport.
    if air_transport == 0 and game_s < 420:
        return "air_transport"
    return "air_ground"


def _normalize_options(options) -> list[dict]:
    out: list[dict] = []
    for raw in options or ():
        if not isinstance(raw, dict):
            continue
        kind = raw.get("type")
        if not isinstance(kind, str) or not kind.strip():
            continue
        out.append(
            {
                "type": kind.strip().lower(),
                "cost": raw.get("cost"),
                "aa": bool(raw.get("aa")),
                "tier": raw.get("tier", 1),
            }
        )
    return out


def _cost_value(option: dict) -> float | None:
    cost = option.get("cost")
    if cost is None:
        return None
    try:
        return float(cost)
    except (TypeError, ValueError):
        return None


def _affordable(options: list[dict], credits: float) -> list[dict]:
    costs = [c for c in (_cost_value(o) for o in options) if c is not None]
    if not costs:
        return []
    cheapest = min(costs)
    pool: list[dict] = []
    for option in options:
        cost = _cost_value(option)
        if cost is None:
            continue
        # The cheapest tier skips the 200 credit buffer.
        if cost == cheapest:
            if credits >= cost:
                pool.append(option)
        elif credits >= cost + 200:
            pool.append(option)
    return pool


def _select_type(options: list[dict], credits: float, counts: dict[str, int]) -> str | None:
    if not options:
        return None
    if len(options) == 1 and _cost_value(options[0]) is None:
        return options[0]["type"]

    pool = _affordable(options, credits)
    if not pool:
        return None
    best = min(
        pool,
        key=lambda o: (counts.get(o["type"], 0), -(_cost_value(o) or 0.0)),
    )
    return best["type"]


def _cheapest_type(options: list[dict]) -> str | None:
    if not options:
        return None
    if len(options) == 1 and _cost_value(options[0]) is None:
        return options[0]["type"]
    numeric = [o for o in options if _cost_value(o) is not None]
    if not numeric:
        return None
    return min(numeric, key=_cost_value)["type"]


def turret_choice(
    options,
    *,
    credits,
    air_threat: bool,
    enemy_air: int,
    force_ground: bool,
    counts: dict[str, int],
) -> str | None:
    """Choose a turret variant from the affordable ladder, balancing built counts."""
    opts = _normalize_options(options)
    if not opts:
        return None

    ground = [o for o in opts if not o["aa"] and o["type"] in GROUND_LADDER]
    anti_air = [o for o in opts if o["aa"] and o["type"] in AA_LADDER]
    budget = float(credits) if credits is not None else 0.0

    if force_ground:
        if not ground:
            return None
        selected = _select_type(ground, budget, counts)
        return selected if selected is not None else _cheapest_type(ground)

    if air_threat:
        if anti_air:
            selected = _select_type(anti_air, budget, counts)
            if selected is not None:
                return selected
        # No affordable AA option: fall back to ground.
        if ground:
            selected = _select_type(ground, budget, counts)
            return selected if selected is not None else _cheapest_type(ground)
        return None

    if ground:
        selected = _select_type(ground, budget, counts)
        return selected if selected is not None else _cheapest_type(ground)

    if anti_air:
        selected = _select_type(anti_air, budget, counts)
        return selected if selected is not None else _cheapest_type(anti_air)

    return None
