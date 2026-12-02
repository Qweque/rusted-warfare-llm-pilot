"""Model-authored directives + a fast goal executor.

The LLM is the commander, but it must not sit in the 0.5 s game tick: one
remote call is 1-3 s.  So the model writes a *directive* every few seconds
(targets, build priority, army mix, posture, validity window) and the game
loop evaluates it every tick.  Conditions that need instant reaction are
expressed as priorities/targets in the directive, so the executor can react in
one tick without the model being in the loop.

The executor below contains no strategy of its own: it only walks the priority
list the model wrote and turns the first unmet target into the existing macro
action id.  Placement, action ids and footprint resolution stay in
``action_mapping`` (mechanical legality, not strategy).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

ECON_KINDS = ("extractor", "factory", "turret", "air_factory", "upgrade_extractor")
POSTURES = ("defend", "attack", "produce")

ECON_ACTION = {
    "extractor": 1,
    "factory": 2,
    "turret": 3,
    "air_factory": 7,
    "upgrade_extractor": 4,
}
COUNT_KEY = {
    "extractor": "extractor",
    "factory": "factory",
    "turret": "turret",
    "air_factory": "airfactory",
}

MAX_TARGET = 30
MAX_AA_HULLS = 20


@dataclass
class Directive:
    """One model decision, valid until ``valid_until_game_s``."""

    econ_priority: tuple[str, ...] = ()
    targets: dict[str, int] = field(default_factory=dict)
    upgrade_extractor: bool = False
    tank_share: float = 0.5
    artillery_share: float = 0.5
    aa_hulls: int = 0
    posture: str = "produce"
    valid_until_game_s: float = 0.0
    reason: str = ""

    def expired(self, game_s: float) -> bool:
        return game_s > self.valid_until_game_s

    def as_dict(self) -> dict[str, Any]:
        return {
            "econ_priority": list(self.econ_priority),
            "targets": dict(self.targets),
            "upgrade_extractor": self.upgrade_extractor,
            "tank_share": self.tank_share,
            "artillery_share": self.artillery_share,
            "aa_hulls": self.aa_hulls,
            "posture": self.posture,
            "valid_until_game_s": self.valid_until_game_s,
            "reason": self.reason,
        }


def _number(value, default=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number:  # NaN
        return default
    return number


def _clamp_int(value, low, high, default=0):
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


def parse_directive(payload: Mapping[str, Any], now_s: float = 0.0,
                    default_ttl_s: float = 20.0) -> Directive:
    """Validate one model reply.  Raises ``ValueError`` when unusable.

    Accepts the strict schema documented in ``docs/LLM_COMMANDER.md``; unknown
    keys are ignored so the model can add reasoning fields without breaking
    the executor.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("directive must be an object")
    priority = payload.get("econ_priority") or []
    if not isinstance(priority, list):
        raise ValueError("econ_priority must be a list")
    cleaned_priority = []
    for item in priority:
        name = str(item).strip().lower()
        if name in ECON_KINDS and name not in cleaned_priority:
            cleaned_priority.append(name)
    if not cleaned_priority:
        raise ValueError("econ_priority has no known entry")

    raw_targets = payload.get("targets") or {}
    if not isinstance(raw_targets, Mapping):
        raise ValueError("targets must be an object")
    targets = {}
    for name in COUNT_KEY:
        targets[name] = _clamp_int(raw_targets.get(name, 0), 0, MAX_TARGET)
    # An upgrade target of 1 means "keep upgrading extractors".
    upgrade_extractor = bool(payload.get("upgrade_extractor",
                                         raw_targets.get("upgrade_extractor", 0)))

    tank_share = _number(payload.get("tank_share"), 0.5)
    artillery_share = _number(payload.get("artillery_share"), 0.5)
    total = tank_share + artillery_share
    if total <= 0:
        raise ValueError("army shares must not both be zero")
    tank_share = max(0.0, min(1.0, tank_share / total))
    artillery_share = 1.0 - tank_share

    posture = str(payload.get("posture", "produce")).strip().lower()
    if posture not in POSTURES:
        raise ValueError(f"unknown posture: {posture!r}")

    until = _number(payload.get("valid_until_game_s"), now_s + default_ttl_s)
    if until <= now_s:
        until = now_s + default_ttl_s

    return Directive(
        econ_priority=tuple(cleaned_priority),
        targets=targets,
        upgrade_extractor=upgrade_extractor,
        tank_share=tank_share,
        artillery_share=artillery_share,
        aa_hulls=_clamp_int(payload.get("aa_hulls"), 0, MAX_AA_HULLS),
        posture=posture,
        valid_until_game_s=until,
        reason=str(payload.get("reason", ""))[:300],
    )


def goal_step(directive: Directive, counts: Mapping[str, int], game_s: float,
              air_threat: bool = False, aa_hulls: int = 0,
              extractor_cap: int | None = None) -> tuple[int, int]:
    """Turn the directive into the existing ``(econ, army)`` macro pair.

    ``counts`` needs the keys ``extractor``, ``factory``, ``turret``,
    ``airfactory``, ``tank``, ``artillery`` and ``air``.  This is a pure
    goal walk: no timing thresholds, no fixed build order — both come from the
    model's ``econ_priority``/``targets``.
    """
    econ = 0
    for name in directive.econ_priority:
        if name == "upgrade_extractor":
            if directive.upgrade_extractor and counts.get("extractor", 0) > 0:
                econ = ECON_ACTION[name]
                break
            continue
        target = int(directive.targets.get(name, 0))
        if name == "extractor" and extractor_cap is not None:
            # The map only has so many buildable pools; a target above that
            # can never be met and would pin econ=1 for the whole match
            # (measured in skirmish-llm1: 1462/1462 decisions were econ=1
            # because the model asked for a fourth pool that does not exist).
            target = min(target, extractor_cap)
        if counts.get(COUNT_KEY[name], 0) < target:
            econ = ECON_ACTION[name]
            break

    tanks = int(counts.get("tank", 0))
    artillery = int(counts.get("artillery", 0))
    ground = tanks + artillery
    tank_ratio = tanks / ground if ground else 0.5

    if directive.posture == "attack":
        army = 3
    elif directive.posture == "defend":
        army = 4
    else:
        # Production follows the mix the model asked for: train whichever
        # hull is under its share.
        if ground == 0 or tank_ratio < directive.tank_share:
            army = 1
        else:
            army = 2
    if air_threat and directive.aa_hulls > aa_hulls:
        # The AA hull is a hard counter the model asked for; it rides the
        # tank branch (the planner swaps one factory to it).
        army = 1
    return int(econ), int(army)
