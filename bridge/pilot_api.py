"""Script-facing read/operate API for the running game.

The agent already streams observations over 127.0.0.1:41234 and accepts the
verbs ``delegate``, ``move``, ``build``, ``train`` and ``upgrade``.  This module
turns that into a small typed client so a script can:

    pilot = Pilot().start()
    obs = pilot.observe()
    ids = pilot.mobile_units()
    pilot.delegate(ids)
    pilot.move(ids, 40, 60)

Every command carries a task, a basis string, a validity window and returns the
real receipt; ids and action ids are validated against the latest observation
before anything is sent.  This is the direct-command channel, not the
mouse/keyboard pilot: use it only where the user has authorized command access.

Usage:
    python -m bridge.pilot_api status
    python -m bridge.pilot_api move 40 60 --ids 123,124
"""

from __future__ import annotations

import argparse
import json
import time
import uuid

from .rts.contracts import Command, Receipt, ReceiptStage, Role
from .rts.game_link import GameLink

ECON_VERBS = ("delegate", "move", "build", "train", "upgrade", "act", "board")


class PilotError(RuntimeError):
    def __init__(self, message: str, receipt: Receipt | None = None):
        super().__init__(message)
        self.receipt = receipt


class Pilot:
    def __init__(self, link: GameLink | None = None, task_id: str = "pilot-api",
                 valid_for_s: int = 10, actor: Role = Role.COMMANDER, *,
                 host: str = "127.0.0.1", port: int = 41234):
        self.link = link or GameLink(host=host, port=port)
        self.task_id = task_id
        self.valid_for_s = valid_for_s
        self.actor = actor
        self._owns_link = link is None
        # Receipts of any implicit delegation issued by the last order call.
        self.last_delegation: list[Receipt] = []

    # -------------------------------------------------------------- lifecycle
    def start(self) -> "Pilot":
        self.link.start()
        return self

    def stop(self) -> None:
        if self._owns_link:
            self.link.stop()

    def __enter__(self) -> "Pilot":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # ----------------------------------------------------------------- read
    def observe(self, timeout_s: float = 15.0):
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            obs = self.link.observations.latest
            if obs is not None:
                return obs
            self.link.wait_for_update(0.5)
        raise PilotError("no observation from the game")

    def units(self, *, mobile: bool = False):
        obs = self.observe()
        units = [u for u in obs.own if not u.building]
        if mobile:
            units = [u for u in units if u.domain != "build"]
        return units

    def buildings(self):
        return [u for u in self.observe().own if u.building]

    def funds(self) -> int:
        return self.observe().funds

    def describe(self) -> dict:
        obs = self.observe()
        return {
            "match": obs.match_id, "game_s": obs.game_s, "seq": obs.seq,
            "funds": obs.funds, "own": len(obs.own),
            "mobile": sum(1 for u in obs.own if not u.building),
            "buildings": sum(1 for u in obs.own if u.building),
            "enemies": len(obs.enemies),
        }

    # ---------------------------------------------------------- action lookup
    @staticmethod
    def _details(unit) -> list[dict]:
        return [dict(item) for item in getattr(unit, "action_details", ())]

    def build_action(self, builder_id: int, building_type: str) -> dict:
        builder = self._unit(builder_id)
        for detail in self._details(builder):
            if detail.get("target_type") == building_type and detail.get("building"):
                return detail
        raise PilotError(f"builder {builder_id} has no build action for {building_type}")

    def train_action(self, factory_id: int, unit_type: str) -> dict:
        factory = self._unit(factory_id)
        for detail in self._details(factory):
            if detail.get("target_type") == unit_type and detail.get("produces_unit"):
                return detail
        raise PilotError(f"factory {factory_id} cannot produce {unit_type}")

    def upgrade_action(self, building_id: int, target_type: str | None = None,
                       *, action: str | None = None) -> dict:
        """The upgrade action on ``building_id``.

        ``action`` selects by exact action id, which is the only way to reach
        the compiled factory / laser defence upgrades: their ``target_type``
        is null.  ``target_type`` keeps working for every typed upgrade.
        """
        building = self._unit(building_id)
        for detail in self._details(building):
            if action is not None:
                if detail.get("id") == action:
                    return detail
            elif target_type is not None and detail.get("target_type") == target_type:
                return detail
        if action is not None:
            raise PilotError(f"building {building_id} has no upgrade action {action}")
        raise PilotError(f"building {building_id} cannot upgrade to {target_type}")

    def _unit(self, unit_id: int):
        for unit in self.observe().own:
            if unit.unit_id == unit_id:
                return unit
        raise PilotError(f"unit {unit_id} is not in the latest observation")

    def _check_ids(self, ids) -> list[int]:
        ids = [int(i) for i in ids]
        known = {u.unit_id for u in self.observe().own}
        missing = [i for i in ids if i not in known]
        if missing:
            raise PilotError(f"unknown own units: {missing}")
        return ids

    # --------------------------------------------------------------- operate
    def _ensure_delegated(self, ids) -> None:
        """The agent rejects every order for a unit that is not delegated."""
        self.last_delegation = []
        known = {unit.unit_id: unit for unit in self.observe().own}
        missing = [i for i in ids if i in known and not known[i].delegated]
        if missing:
            self.last_delegation.append(self.delegate(missing, wait=True))

    def _send(self, verb: str, payload: dict, basis: str = "", obs=None) -> str:
        if verb not in ECON_VERBS:
            raise PilotError(f"verb {verb!r} is not exposed")
        obs = obs or self.observe()
        request_id = f"pilot-{verb}-{uuid.uuid4().hex[:10]}"
        self.link.send(Command(
            request_id=request_id, task_id=self.task_id, actor=self.actor,
            verb=verb, created_game_s=obs.game_s,
            valid_until_s=obs.game_s + self.valid_for_s,
            base_seq=obs.seq,
            payload=dict(payload, **({"basis": basis} if basis else {})),
        ))
        return request_id

    def wait(self, request_id: str, timeout_s: float = 10.0, *,
             accept_accepted: bool = True) -> Receipt:
        """Wait for the agent's verdict.

        The agent's final receipt for delegate/move/build/train/upgrade is
        ``accepted`` (it never sends ``done``); ``accepted_count`` tells how
        many units were confirmed.  Failures arrive as ``failed``.
        """
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            receipt = self.link.receipts.get(request_id)
            if receipt is not None:
                if receipt.stage == ReceiptStage.FAILED:
                    raise PilotError(f"{request_id} failed: {receipt.detail}", receipt)
                if receipt.stage.terminal:
                    return receipt
                if accept_accepted and receipt.stage == ReceiptStage.ACCEPTED:
                    return receipt
            self.link.wait_for_update(0.5)
        raise PilotError(f"no receipt for {request_id} within {timeout_s}s")

    def _ids_from(self, unit_ids, obs, *, skip_missing: bool) -> list[int]:
        ids = [int(i) for i in unit_ids]
        known = {unit.unit_id for unit in obs.own}
        missing = [i for i in ids if i not in known]
        if missing and not skip_missing:
            raise PilotError(f"unknown own units: {missing}")
        live = [i for i in ids if i in known]
        if not live:
            raise PilotError("all requested units are gone")
        return live

    def delegate(self, unit_ids, *, wait: bool = True,
                 skip_missing: bool = False) -> Receipt:
        obs = self.observe()
        ids = self._ids_from(unit_ids, obs, skip_missing=skip_missing)
        rid = self._send("delegate", {"unit_ids": ids}, "pilot-api delegate", obs)
        # The agent acknowledges delegation with ``accepted``; there is no
        # separate ``done`` stage for this verb.
        return self.wait(rid, accept_accepted=True) if wait else rid

    def move(self, unit_ids, x: int, y: int, *, basis: str = "", wait: bool = True,
             skip_missing: bool = False):
        obs = self.observe()
        ids = self._ids_from(unit_ids, obs, skip_missing=skip_missing)
        rid = self._send("move", {"unit_ids": ids, "x": int(x), "y": int(y)},
                         basis or f"move to ({x},{y})", obs)
        return self.wait(rid) if wait else rid

    def build(self, builder_ids, building_type: str, x: int, y: int, *,
              action: str | None = None, footprint: dict | list | None = None,
              basis: str = "", wait: bool = True, skip_missing: bool = False):
        obs = self.observe()
        builders = self._ids_from(builder_ids, obs, skip_missing=skip_missing)
        self._ensure_delegated(builders)
        detail = self.build_action(builders[0], building_type)
        footprint = footprint or detail.get("footprint") or {}
        # The agent's BuildPayload takes exactly one of ``builder`` (with x/y)
        # or ``builders`` (with target), and wants the footprint as [w, h].
        if len(builders) == 1:
            payload = {"builder": builders[0], "x": int(x), "y": int(y)}
        else:
            payload = {"builders": builders, "target": [int(x), int(y)]}
        payload["action"] = action or detail["id"]
        payload["building"] = building_type
        if isinstance(footprint, dict) and "w" in footprint and "h" in footprint:
            payload["footprint"] = [int(footprint["w"]), int(footprint["h"])]
        elif isinstance(footprint, (list, tuple)) and len(footprint) == 2:
            payload["footprint"] = [int(footprint[0]), int(footprint[1])]
        rid = self._send("build", payload, basis or f"build {building_type} at ({x},{y})")
        return self.wait(rid) if wait else rid

    def train(self, factory_id: int, unit_type: str, *, action: str | None = None,
              basis: str = "", wait: bool = True):
        self._check_ids([factory_id])
        self._ensure_delegated([factory_id])
        detail = self.train_action(factory_id, unit_type)
        rid = self._send("train", {"factory": int(factory_id),
                                   "action": action or detail["id"]},
                         basis or f"train {unit_type} at factory {factory_id}")
        return self.wait(rid) if wait else rid

    def upgrade(self, building_id: int, target_type: str | None = None, *,
                action: str | None = None, basis: str = "", wait: bool = True):
        building = self._unit(building_id)
        self._ensure_delegated([building_id])
        detail = self.upgrade_action(building_id, target_type, action=action)
        # Null-target upgrades (compiled factory / laser defence) upgrade the
        # building in place; the agent accepts its current type as the label.
        label = (detail.get("target_type") or target_type
                 or str(getattr(building, "type", "") or ""))
        rid = self._send("upgrade", {
            "target_unit_id": int(building_id),
            "action": action or detail["id"],
            "building": label,
            "x": int(building.point.x), "y": int(building.point.y),
        }, basis or f"upgrade {building_id} to {label}")
        return self.wait(rid) if wait else rid

    def act(self, unit_ids, action: str, x: int | None = None, y: int | None = None,
            target_unit_id: int | None = None, *, basis: str = "",
            wait: bool = True, skip_missing: bool = False):
        obs = self.observe()
        ids = self._ids_from(unit_ids, obs, skip_missing=skip_missing)
        self._ensure_delegated(ids)
        payload = {"unit_ids": ids, "action": str(action)}
        if x is not None and y is not None:
            payload["x"] = int(x)
            payload["y"] = int(y)
        if target_unit_id is not None:
            payload["target_unit_id"] = int(target_unit_id)
        rid = self._send("act", payload, basis or f"act {action}")
        return self.wait(rid) if wait else rid

    def board(self, unit_ids, transport_id: int, *, basis: str = "",
              wait: bool = True, skip_missing: bool = False):
        obs = self.observe()
        ids = self._ids_from(unit_ids, obs, skip_missing=skip_missing)
        self._ensure_delegated(ids)
        rid = self._send(
            "board", {"unit_ids": ids, "target_unit_id": int(transport_id)},
            basis or f"board transport {transport_id}")
        return self.wait(rid) if wait else rid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["status", "move", "build", "train", "upgrade"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--ids", default="")
    ap.add_argument("--port", type=int, default=41234)
    args = ap.parse_args()

    with Pilot(port=args.port) as pilot:
        print(json.dumps(pilot.describe(), ensure_ascii=False))
        if args.command == "status":
            return
        ids = [int(i) for i in args.ids.split(",") if i.strip()]
        if args.command == "move":
            x, y = int(args.args[0]), int(args.args[1])
            pilot.delegate(ids)
            receipt = pilot.move(ids, x, y)
            print("move", receipt)
        else:
            print(f"{args.command}: use the Python API for typed payloads")


if __name__ == "__main__":
    main()
