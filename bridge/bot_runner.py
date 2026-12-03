"""Autonomous decision loop (0.5 s default) for the running game.

The loop is deliberately thin: read the latest ``Observation`` -> featurize it
exactly like ``rl.real_bc.featurize`` -> let the policy pick the macro
``(econ, army)`` -> ask ``bridge.action_mapping.plan_actions`` for concrete
commands -> execute them through :class:`bridge.pilot_api.Pilot` and log every
decision as JSONL.

``action_mapping`` is imported lazily so this module still imports (and its
tests still run) while that file is being written in parallel.  Injecting
``planner=`` and ``policy=`` makes the whole loop testable without a game,
network or checkpoint.

Usage:
    python -m bridge.bot_runner --port 41236
    python -m bridge.bot_runner --dry-run --interval 2.0
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import sys
import time
from collections import deque
from datetime import datetime
from typing import Any, Callable, Mapping

import numpy as np

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 41236
DEFAULT_CHECKPOINT = "rl/runs/teacher_bc_r19/pretrained.pt"
FALLBACK_CHECKPOINT = "rl/runs/teacher_bc_r20_cand/pretrained.pt"
DEFAULT_LOG_DIR = "rl/runs/bot"
DEFAULT_INTERVAL = 0.5

GRID = 8
MAX_TIME = 600.0
# Edited modules are reloaded on the next decision, so a fix can land in the
# match that is already running instead of waiting for a game restart.  Every
# import of these modules inside the loop is lazy, so a reload is all it takes.
HOT_MODULES = ("rl.real_bc", "rl.ai_dump", "rl.ppo", "rl.unit_stats",
               "bridge.scripted_macro", "bridge.llm_directive",
               "bridge.action_mapping")
DEDUPE_WINDOW_S = 10.0
# An extractor upgrade keeps reporting "T1 with an available T2 action" until it
# completes, which took 19 s -> ~47 s in 1v1zd, so the generic 10 s window
# re-clicked the same upgrade 3-4 times.  Resubmitting cannot speed it up and
# risks paying twice; wait longer than a measured T2 upgrade.
UPGRADE_DEDUPE_WINDOW_S = 35.0
# Game seconds a placed building has to show up in a snapshot before the site
# is treated as refused by the game (wrong terrain, hidden obstacle, ...).
# A builder can spend a long time walking to the site.  Measured in 1v1zd: the
# 39-cell pool was submitted at 8 s and the extractor showed up around 30 s,
# i.e. ~0.55 cells/s; the old 0.8 s/cell estimate declared the home pool
# refused while the builder was still walking and blocked it for 90 s, which
# cost the whole economy twice.
BUILD_SETTLE_BASE_S = 6.0
BUILD_SECONDS_PER_CELL = 1.8
# Cap for "the builder is still walking, extend the window" refreshes.  Without
# it a builder that never reaches a refused site would be retried forever.
BUILD_MAX_WAIT_S = 60.0

# A refused site is avoided for this long, then retried.  Resource pools get
# temporarily occupied (an attacker on the tile, a dying extractor) and a
# permanent block would lose the pool for the rest of the match.
BLOCKED_TTL_S = 90.0
# A home pool (inside FAR_SITE_CELLS) is the income floor: even a genuinely
# refused rebuild must be retried soon.  Measured in 1v1zd, the home pool was
# blocked twice for 90 s each time and the bot had no extractor from 200 s to
# the end of the match.
NEAR_SITE_BLOCK_TTL_S = 25.0

# A site this far from the command centre whose builder died before placing
# anything is treated as held by the enemy (the extractor is usually invisible
# under fog), not as bad luck.
FAR_SITE_CELLS = 15.0

# How fast the last seen enemy force fades from the policy input.  The client
# only sees its own vision; without memory the policy reads a hidden army as
# zero and attacks anyway.  120 s means half the remembered force is gone
# after two minutes without a sighting.
_ENEMY_MEMORY_HALF_LIFE_S = 120.0

# Count keys the enemy memory tracks (positions are never remembered, only
# counts; the range features therefore always use the visible enemy).
_COUNT_KEYS = ("builder", "extractor", "extractor2", "extractor3", "factory",
               "factory2", "turret", "turret2", "tank", "artillery", "scout",
               "air", "mobile", "aa", "queue", "idle_builders")


# --------------------------------------------------------------- featurize
def _unit_snapshot(unit) -> dict[str, Any]:
    """``UnitObservation`` -> the dict shape ``rl.real_bc.featurize`` reads."""
    point = getattr(unit, "point", None)
    return {
        "id": int(getattr(unit, "unit_id", 0)),
        "type": str(getattr(unit, "type", "")),
        "domain": str(getattr(unit, "domain", "")),
        "x": float(getattr(point, "x", 0.0)),
        "y": float(getattr(point, "y", 0.0)),
        "hp": float(getattr(unit, "hp", 0)),
        "max_hp": float(getattr(unit, "max_hp", 0)),
        "building": bool(getattr(unit, "building", False)),
        "action": str(getattr(unit, "action", "")),
        "production_queue": list(getattr(unit, "production_queue", ()) or ()),
    }


def featurize_observation(obs, map_data: Mapping[str, Any] | None,
                          enemy_memory: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
    """Convert an ``Observation`` to the policy input ``{"scalars","grid"}``.

    There is exactly one featurizer: this converts the typed observation to
    the recording shape and calls :func:`rl.real_bc.featurize`, so training
    and live play cannot drift apart (they did once: the live copy kept the
    old 24-scalar layout after the training layout grew).

    ``enemy_memory`` carries the last known enemy *counts* across calls.  The
    client only ever sees its own vision, so a feed-forward policy would read
    ``theirs = 0`` whenever the enemy is out of sight and conclude that the
    map is empty (measured: it kept attacking with 14 tanks against a 66-unit
    AI that was merely unseen).  Like a human player it remembers the last
    sighting and lets it fade (half-life below).
    """
    from rl.real_bc import count_units, featurize

    own = [_unit_snapshot(unit) for unit in obs.own or ()]
    enemies = [_unit_snapshot(unit) for unit in obs.enemies or ()]
    _, visible = count_units(own, enemies)
    theirs = dict(visible)
    if enemy_memory is not None:
        game_s = float(obs.game_s)
        age = max(0.0, game_s - float(enemy_memory.get("at", game_s)))
        factor = 0.5 ** (age / _ENEMY_MEMORY_HALF_LIFE_S)
        remembered = enemy_memory.get("counts") or {}
        for key in _COUNT_KEYS:
            theirs[key] = max(int(visible.get(key, 0)),
                              int(round(float(remembered.get(key, 0)) * factor)))
        enemy_memory["counts"] = {key: int(theirs[key]) for key in _COUNT_KEYS}
        enemy_memory["at"] = game_s
    snap = {"game_s": float(obs.game_s),
            "team": {"funds": float(obs.funds)},
            "own": own, "visible_enemies": enemies}
    return featurize(map_data or {}, snap, "local", enemy_counts=theirs)


def commander_counts(obs):
    """Counts for the goal walk plus the number of AA-capable hulls."""
    from rl.real_bc import classify_building, classify_unit

    from .action_mapping import _AA_UNIT_TYPES

    counts = {"extractor": 0, "factory": 0, "turret": 0, "airfactory": 0,
              "tank": 0, "artillery": 0, "air": 0}
    aa_hulls = 0
    for unit in obs.own or ():
        kind_name = getattr(unit, "type", "") or ""
        if getattr(unit, "building", False):
            classified = classify_building(kind_name)
            if classified is None:
                continue
            base, _tier = classified
            if base in counts:
                counts[base] += 1
            if "airfactory" in kind_name.lower():
                counts["airfactory"] += 1
        else:
            kind = classify_unit(kind_name)
            if kind in counts:
                counts[kind] += 1
            if kind_name in _AA_UNIT_TYPES:
                aa_hulls += 1
    return counts, aa_hulls


# --------------------------------------------------------------- checkpoint
def resolve_checkpoint(path: str | None = None) -> str:
    """Return an existing checkpoint, falling back to the BC pretrain."""
    candidate = path or DEFAULT_CHECKPOINT
    if os.path.isfile(candidate):
        return candidate
    if (os.path.abspath(candidate) == os.path.abspath(DEFAULT_CHECKPOINT)
            and os.path.isfile(FALLBACK_CHECKPOINT)):
        return FALLBACK_CHECKPOINT
    raise FileNotFoundError(f"checkpoint not found: {candidate}")


def _choose(logit, generator=None, temperature: float = 1.0,
            explore: float = 0.0, top_k: int = 2) -> int:
    """Sample one macro action; ``explore`` leaves the mode now and then."""
    import torch

    logit = logit.detach().flatten().float()
    if temperature != 1.0 and temperature > 0:
        logit = logit / float(temperature)
    probs = torch.softmax(logit, dim=-1)
    if explore > 0.0 and top_k > 1:
        draw = torch.rand((), generator=generator).item()
        if draw < explore:
            order = torch.argsort(probs, descending=True)
            candidates = order[1:top_k]
            if candidates.numel():
                pick = torch.randint(candidates.numel(), (), generator=generator)
                return int(candidates[pick].item())
    return int(torch.multinomial(probs, 1, generator=generator).item())


def load_policy(checkpoint: str | None = None, device: str = "cpu", *,
                temperature: float = 1.0, explore: float = 0.0,
                top_k: int = 2, seed: int | None = None):
    """Load an ActorCritic on CPU and return ``(policy, path)``."""
    import torch

    from rl.ai_dump import load_compatible
    from rl.ppo import ActorCritic, to_tensors
    from rl.real_bc import ECON_NAMES, GRID_PLANES, PRODUCE_NAMES, SCALARS

    if not 0.0 <= explore <= 1.0:
        raise ValueError("explore must be within [0, 1]")
    path = resolve_checkpoint(checkpoint)
    torch_device = torch.device(device)
    data = torch.load(path, map_location="cpu")
    state = data["model"] if isinstance(data, dict) and "model" in data else data
    # Always run the current action space: old checkpoints are widened into it
    # (new economy rows and production classes start at near-zero probability).
    net = ActorCritic(n_scalars=SCALARS, in_channels=GRID_PLANES,
                      econ_classes=len(ECON_NAMES),
                      produce_classes=len(PRODUCE_NAMES)).to(torch_device)
    load_compatible(net, state)
    net.eval()
    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))

    def policy(features):
        scalars, grid = to_tensors(features, torch_device)
        with torch.no_grad():
            out = net(scalars, grid)
        logits = [out[0], out[1]]
        if len(out) == 4:
            logits.append(out[2])
        # Exploration applies to what is built and trained; the stance head
        # (index 1) keeps its sampled behaviour so early defence is not rolled.
        picks = [_choose(logit, generator, temperature,
                         0.0 if index == 1 else explore, top_k)
                 for index, logit in enumerate(logits)]
        return tuple(picks)

    return policy, path


# --------------------------------------------------------------- helpers
def action_key(action: Mapping[str, Any]):
    """Dedupe key for one planned action (``None`` = always execute)."""
    kind = action.get("kind")
    if kind == "build":
        return ("build", str(action["building"]), int(action["x"]), int(action["y"]))
    if kind == "upgrade":
        return ("upgrade", int(action["target_unit_id"]))
    if kind == "train":
        return ("train", int(action["factory"]), str(action["unit_type"]))
    if kind == "move":
        ids = tuple(sorted({int(unit_id) for unit_id in action["unit_ids"]}))
        # 目标点不放进键里：由 _is_duplicate 按“移动不超过 1 格”单独判定。
        return ("move", ids)
    if kind == "delegate":
        ids = tuple(sorted({int(unit_id) for unit_id in action["unit_ids"]}))
        return ("delegate", ids)
    if kind == "act":
        ids = tuple(sorted({int(unit_id) for unit_id in action["unit_ids"]}))
        return ("act", ids, str(action.get("action")),
                int(action.get("target_unit_id") or 0))
    if kind == "board":
        ids = tuple(sorted({int(unit_id) for unit_id in action["unit_ids"]}))
        return ("board", ids, int(action["target_unit_id"]))
    return None


def _owned_cells(own) -> set[tuple[int, int]]:
    """Grid cells covered by own buildings (same convention as the planner)."""
    cells: set[tuple[int, int]] = set()
    for unit in own or ():
        if not getattr(unit, "building", False):
            continue
        point = getattr(unit, "point", None)
        if point is None:
            continue
        px, py = int(point.x), int(point.y)
        footprint = getattr(unit, "footprint", None)
        # The agent reports footprint as a dict ``{"w", "h", "ox", "oy"}`` in
        # the observation; a 4-tuple only appears in hand-built fixtures.
        # Reading only the tuple form reserved the anchor cell alone, so a
        # finished 3x5 factory did not cover the cells the runner was watching
        # for its own site - the watch never cleared and its price stayed
        # reserved forever.
        if isinstance(footprint, Mapping):
            try:
                w = int(footprint.get("w", 1))
                h = int(footprint.get("h", 1))
                ox = int(footprint.get("ox", 0))
                oy = int(footprint.get("oy", 0))
            except (TypeError, ValueError):
                w = h = 1
                ox = oy = 0
            left, top = px + ox, py + oy
        elif (isinstance(footprint, tuple) and len(footprint) == 4
                and all(type(value) is int for value in footprint)):
            w, h, ox, oy = footprint
            left, top = px + ox, py + oy
        else:
            # Unknown footprint: conservatively reserve the anchor cell only.
            w = h = 1
            left, top = px, py
        if w < 1 or h < 1:
            w = h = 1
        for dy in range(h):
            for dx in range(w):
                cells.add((left + dx, top + dy))
    return cells


def _own_command_center(own):
    """Grid position of the own command centre, or None."""
    for unit in own or ():
        if not getattr(unit, "building", False):
            continue
        if "commandcenter" not in (getattr(unit, "type", "") or "").lower():
            continue
        point = getattr(unit, "point", None)
        if point is not None:
            return int(point.x), int(point.y)
    return None


def _enemy_near_rect(enemies, anchor, size, margin: float) -> bool:
    """True when a visible enemy stands on or next to a footprint rect."""
    w, h = size
    left, top = int(anchor[0]), int(anchor[1])
    right, bottom = left + int(w) - 1, top + int(h) - 1
    for unit in enemies or ():
        point = getattr(unit, "point", None)
        if point is None:
            continue
        ex, ey = int(point.x), int(point.y)
        dx = max(left - ex, 0, ex - right)
        dy = max(top - ey, 0, ey - bottom)
        if max(dx, dy) <= margin:
            return True
    return False


def _receipt_record(receipt) -> dict[str, Any]:
    stage = getattr(receipt, "stage", None)
    return {
        "request_id": getattr(receipt, "request_id", None),
        "stage": getattr(stage, "value", stage),
        "game_s": getattr(receipt, "game_s", None),
        "accepted_count": getattr(receipt, "accepted_count", None),
        "detail": getattr(receipt, "detail", None),
    }


# ------------------------------------------------------------------ runner
class BotRunner:
    """One decision loop around ``Pilot`` + ``plan_actions``.

    ``planner`` and ``policy`` are injectable for tests.  The planner signature
    is ``planner(features, map_data, econ, army) -> list[dict]``; the policy
    signature is ``policy(features) -> (econ, army)``.
    """

    def __init__(
        self,
        pilot,
        *,
        planner: Callable[..., list[dict]] | None = None,
        policy: Callable[[dict[str, np.ndarray]], tuple[int, int]] | None = None,
        interval: float = DEFAULT_INTERVAL,
        dry_run: bool = False,
        log_dir: str = DEFAULT_LOG_DIR,
        checkpoint: str | None = None,
        scripted: str | None = None,
        commander=None,
        temperature: float = 1.0,
        explore: float = 0.0,
        top_k: int = 2,
        seed: int | None = None,
        max_minutes: float = 0.0,
        dedupe_window_s: float = DEDUPE_WINDOW_S,
        game_speed: float = 1.0,
        auto_speed: bool = False,
        speed_target_s: float = 2.0,
        speed_min: float = 1.0,
        speed_max: float = 200.0,
        speed_setter: Callable[[float], None] | None = None,
        observe_timeout_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        printer: Callable[[str], None] = print,
    ) -> None:
        if interval < 0:
            raise ValueError("interval must be non-negative")
        if max_minutes < 0:
            raise ValueError("max_minutes must be non-negative")
        self.pilot = pilot
        # (match_id, rows, resources) of the last map report line.
        self._map_report = None
        # request_id -> kind for commands whose receipt has not arrived yet.
        self._pending: dict[str, str] = {}
        self.planner = planner
        self._policy_injected = policy
        self._loaded_policy = None
        self.interval = float(interval)
        self.dry_run = bool(dry_run)
        self.log_dir = log_dir
        self.checkpoint = checkpoint
        self.checkpoint_used: str | None = None
        if not 0.0 <= explore <= 1.0:
            raise ValueError("explore must be within [0, 1]")
        self.temperature = float(temperature)
        self.explore = float(explore)
        self.top_k = int(top_k)
        self.seed = seed
        # A hand-written macro policy can stand in for the network to separate
        # translation/mechanic failures from policy failures.
        if scripted is not None:
            from .scripted_macro import make_scripted
            self.scripted = make_scripted(scripted)
        else:
            self.scripted = None
        # The LLM commander replaces both the checkpoint and the macro: it
        # publishes directives asynchronously and the tick only executes them.
        self.commander = commander
        self.max_minutes = float(max_minutes)
        self.dedupe_window_s = float(dedupe_window_s)
        # 移动去重窗口按倍速放大：10 游戏秒在 100x 下只有 0.1 真实秒，
        # 满编时每帧重发整支军队会把发送/回执通道堵满（12:13 OOM）。
        self.dedupe_scale = max(1.0, float(game_speed))
        # 倍速跟随推理：目标是一步决策推进 speed_target_s 游戏秒。
        # 实际周期由“等下一帧 + 推理 + 发命令”决定，控制器用最近决策周期的
        # 中位数反推倍速，所以模型快则游戏快、模型慢则游戏慢。
        self.auto_speed = bool(auto_speed)
        self.speed_target_s = float(speed_target_s)
        self.speed_min = float(speed_min)
        self.speed_max = float(speed_max)
        self.speed_setter = speed_setter
        self._speed_value = max(self.speed_min,
                                min(self.speed_max, float(game_speed)))
        self._speed_samples: deque[float] = deque(maxlen=64)
        self._speed_changed_at = -1e9
        self._last_decision_game_s: float | None = None
        self.observe_timeout_s = float(observe_timeout_s)
        self._clock = clock
        self._sleep = sleep
        self._print = printer

        self._recent: dict[tuple, float] = {}
        # 每组单位的上一个移动目标（时间, x, y），用于容忍 1 格抖动。
        self._move_targets: dict[tuple, tuple[float, int, int]] = {}
        self._match_id: str | None = None
        # interval 0 = 每帧决策：记住上一帧已经在同一快照上决策过，等待下一帧。
        self._last_decision_seq: int | None = None
        # Last place an enemy was seen this match; drives attack orders when
        # nothing is currently in sight (client fog).
        self._enemy_hint: tuple[int, int] | None = None
        # Last known enemy force, fed to the policy because the client only
        # sees its own vision.  Cleared on a match change.
        self._enemy_memory: dict[str, Any] = {}
        # Build sites the game refused.  Some cells look free to the client but
        # the engine rejects the placement forever; without this feedback the
        # planner keeps choosing the same dead spot (observed: a whole match
        # with no building after 200 s).
        self._blocked_cells: set[tuple[int, int]] = set()
        # Blocked cells expire: a resource pool can be temporarily occupied
        # (an attacker standing on it, a wreck, a just-destroyed own extractor)
        # and a permanent block then loses the pool for the whole match
        # (measured in 1v1w: the 83,77 site was blocked at 300 s and never
        # retried, so income stayed at the 29/s base rate until the end).
        self._blocked_at: dict[tuple[int, int], float] = {}
        # Far pools that failed repeatedly are held by an invisible enemy
        # extractor: retrying every 90 s only kills builders (show51: the
        # (79,52)/(23,53) pools were re-ordered 12 times and burned 64
        # builders).  Two strikes make the block permanent for the match.
        self._site_strikes: dict[tuple[int, int], int] = {}
        self._perma_blocked: set[tuple[int, int]] = set()
        # anchor -> (submitted_game_s, building, (w, h), builder_ids,
        #            allowance_s, first_submitted_game_s, nearest_at_submit)
        self._build_watches: dict[tuple[int, int], tuple[float, str, tuple[int, int],
                                                        tuple[int, ...], float, float,
                                                        float]] = {}
        # Movement stance of the previous decision and a one-decision vote that
        # has not been confirmed yet (see ``_stable_stance``).
        self._last_stance: int | None = None
        self._pending_stance: int | None = None

        os.makedirs(log_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.log_path = os.path.join(log_dir, f"session-{stamp}.jsonl")
        # 100x 满编一帧就上千条命令/回执；每条都 open/close 会把决策拖到
        # 8 秒（实测）。保持一个句柄，按批 flush。
        self._log_handle = open(self.log_path, "a", encoding="utf-8")
        self._log_writes = 0

        # Hot reload state: source mtimes seen at start, and the checkpoint
        # mtime of the policy currently in use.  Kept per runner, not global.
        self._hot_mtimes: dict[str, float] = {}
        self._checkpoint_mtime: float | None = None
        self._prime_hot_mtimes()

    # ---------------------------------------------------------- hot reload
    @staticmethod
    def _hot_file(name: str) -> str | None:
        try:
            spec = importlib.util.find_spec(name)
        except Exception:
            return None
        return spec.origin if spec is not None and spec.origin else None

    def _prime_hot_mtimes(self) -> None:
        for name in HOT_MODULES:
            path = self._hot_file(name)
            if path and os.path.isfile(path):
                try:
                    self._hot_mtimes[name] = os.path.getmtime(path)
                except OSError:
                    pass

    def _hot_reload(self) -> None:
        """Reload edited planner/policy modules before the next decision.

        Only modules already imported are reloaded; the loop imports them
        lazily, so a file that is not loaded yet will simply be imported in
        its new form.  A broken edit is reported and the previous module
        stays in use instead of killing the match.
        """
        changed: list[str] = []
        for name in HOT_MODULES:
            path = self._hot_file(name)
            if not path or not os.path.isfile(path):
                continue
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                continue
            previous = self._hot_mtimes.get(name)
            self._hot_mtimes[name] = mtime
            if previous is None or mtime == previous:
                continue
            module = sys.modules.get(name)
            if module is None:
                continue
            try:
                importlib.reload(module)
            except Exception as exc:
                self._print(f"hot reload of {name} failed: {exc}")
                continue
            changed.append(name)
        # Feature width / action space live in rl.real_bc and rl.ppo; a reload
        # of those leaves the loaded network on the old input size and every
        # decision fails with a shape mismatch.  Rebuild it from the same
        # checkpoint (load_compatible widens the first layer).
        if (self._loaded_policy is not None and self._policy_injected is None
                and set(changed) & {"rl.real_bc", "rl.ppo", "rl.ai_dump"}):
            try:
                self._loaded_policy, self.checkpoint_used = load_policy(
                    self.checkpoint_used or self.checkpoint,
                    temperature=self.temperature, explore=self.explore,
                    top_k=self.top_k, seed=self.seed)
                changed.append("policy-rebuilt")
            except Exception as exc:
                self._print(f"policy rebuild after reload failed: {exc}")
        checkpoint = self._reload_checkpoint_if_changed()
        if changed or checkpoint is not None:
            record = {"ts": datetime.now().isoformat(timespec="seconds"),
                      "event": "reload", "modules": changed}
            if checkpoint is not None:
                record["checkpoint"] = checkpoint
            self._write_log(record)
            parts = list(changed)
            if checkpoint is not None:
                parts.append(f"checkpoint {checkpoint}")
            self._print("hot reload: " + ", ".join(parts))

    def _reload_checkpoint_if_changed(self) -> str | None:
        if self._policy_injected is not None or self._loaded_policy is None:
            return None
        path = self.checkpoint_used
        if not path or not os.path.isfile(path):
            return None
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            return None
        previous = self._checkpoint_mtime
        self._checkpoint_mtime = mtime
        if previous is None or mtime == previous:
            return None
        try:
            policy, used = load_policy(
                path, temperature=self.temperature, explore=self.explore,
                top_k=self.top_k, seed=self.seed)
        except Exception as exc:
            self._print(f"checkpoint reload failed: {exc}")
            return None
        self._loaded_policy = policy
        self.checkpoint_used = used
        return used

    # ------------------------------------------------------------ speed
    def speed_match_started(self) -> None:
        """新局开始：清掉上一局的样本（倍速本身保持）。"""
        self._speed_samples.clear()
        self._last_decision_game_s = None

    def _auto_speed_step(self, game_s: float) -> None:
        """让引擎倍速跟随推理速度：一步决策固定推进约 speed_target_s 游戏秒。

        直接量“两次决策之间游戏时间走了多少”，而不是推理耗时——推理慢时
        同样的真实时间内决策更少，游戏时间自然会多走，倍速就降下来。
        决策周期和倍速互相影响（游戏跑得越快越占 CPU），所以只做半量修正，
        每 8 真实秒最多调一次，避免来回抖。
        """
        if not self.auto_speed or self.speed_setter is None:
            return
        previous = self._last_decision_game_s
        self._last_decision_game_s = float(game_s)
        if previous is None:
            return
        delta = float(game_s) - previous
        if delta < 0.0:  # 换局/回退，忽略这一拍
            return
        self._speed_samples.append(delta)
        now = self._clock()
        if len(self._speed_samples) < 64 or now - self._speed_changed_at < 8.0:
            return
        average = sum(self._speed_samples) / len(self._speed_samples)
        if average <= 0.0:
            average = 0.25  # 决策比游戏帧还密：往上加，直到能测出时间
        ratio = (self.speed_target_s / average) ** 0.5
        ratio = max(0.7, min(1.4, ratio))
        desired = max(self.speed_min,
                      min(self.speed_max, self._speed_value * ratio))
        if 0.85 <= desired / max(1e-9, self._speed_value) <= 1.18:
            return
        self._speed_value = desired
        self._speed_changed_at = now
        # 旧样本对应旧倍速，清掉，等新倍速稳定后再判断。
        self._speed_samples.clear()
        self.dedupe_scale = max(1.0, desired)
        # 命令有效期按游戏内秒计，倍速变了同步缩放，保持约 10 真实秒。
        pilot = getattr(self, "pilot", None)
        if pilot is not None and hasattr(pilot, "valid_for_s"):
            pilot.valid_for_s = max(20, int(10 * desired))
        self._print(f"auto speed {desired:.1f}x "
                    f"(game s/decision {average:.2f})")
        try:
            self.speed_setter(desired)
        except Exception as exc:
            self._print(f"speed change failed: {exc}")

    # ------------------------------------------------------------- policy
    def _get_policy(self):
        if self._policy_injected is not None:
            return self._policy_injected
        if self._loaded_policy is None:
            self._loaded_policy, self.checkpoint_used = load_policy(
                self.checkpoint, temperature=self.temperature,
                explore=self.explore, top_k=self.top_k, seed=self.seed)
            try:
                self._checkpoint_mtime = os.path.getmtime(self.checkpoint_used)
            except OSError:
                self._checkpoint_mtime = None
            self._print(f"loaded policy from {self.checkpoint_used}")
        return self._loaded_policy

    def _stable_stance(self, army: int) -> int:
        """Require two consecutive votes to switch between attack and defend.

        The macro head flips between 3 and 4 on single decisions while the
        enemy moves in and out of vision, and every flip re-orders *all*
        mobile units: one defend decision at 147 s recalled the whole army
        from (32,34) to the command centre at (89,85) and the next decision
        sent it out again.  A one-decision vote is treated as noise and the
        previous stance holds.
        """
        if army not in (3, 4):
            # Other stances are not opinions about marching; they must not
            # cancel a pending 3<->4 switch.  Measured in match-27: the head
            # voted 0/1/2 between almost every pair of 3/4 votes, so resetting
            # here made the two-vote guard never fire (174 stance runs, nearly
            # all under 1 s) and the army never sustained a march.
            return army
        if (self._last_stance in (3, 4) and army != self._last_stance
                and self._pending_stance != army):
            self._pending_stance = army
            return int(self._last_stance)
        self._pending_stance = None
        self._last_stance = army
        return army

    def _plan(self, features, map_data, econ: int, army: int, obs=None,
              produce: int | None = None) -> list[dict]:
        if self.planner is not None:
            return list(self.planner(features, map_data, econ, army) or ())
        # ``plan_actions`` works on the raw Observation (unit ids, action ids,
        # coordinates), not on the network features.
        if obs is None:
            raise ValueError("observation is required for the real planner")
        from .action_mapping import plan_actions
        pending_cells, pending_buildings = self._pending_sites()
        return list(plan_actions(obs, map_data, econ, army,
                                 enemy_hint=self._enemy_hint,
                                 blocked_cells=self._blocked_cells,
                                 pending_cells=pending_cells,
                                 pending_buildings=pending_buildings,
                                 funds_reserve=self._pending_reserve(),
                                 produce=produce,
                                 busy_builder_ids=self._busy_builder_ids()) or ())

    def _pending_reserve(self) -> float:
        """Credits already committed to build sites that have not appeared.

        A site is paid for when construction starts, not when the order is
        accepted; training units from every idle factory drained the money
        before the builder arrived and the site was later reported "refused"
        (measured: airFactory at 600 credits, three cells in a row).  Hold the
        price of each in-flight site out of the spendable funds instead.
        """
        prices = {"extractor": 700.0, "airfactory": 1200.0,
                  "factory": 1000.0, "turret": 500.0}
        total = 0.0
        for _anchor, watch in self._build_watches.items():
            building = str(watch[1]).lower()
            for key, price in prices.items():
                if key in building:
                    total += price
                    break
        return total

    def _pending_sites(self):
        """Cells and building types of sites submitted but not seen yet.

        The whole footprint is reserved, not just the anchor: two 3x5
        factories placed one cell apart would overlap and the game would
        refuse the second (observed as four adjacent anti-air tower orders
        within one second in 1v1zh).  ``action_mapping`` also uses the types
        to avoid ordering a second AA tower while the first is in progress.
        """
        pending_cells: set[tuple[int, int]] = set()
        pending_buildings: list[str] = []
        for anchor, (_submitted, building, size, *_rest) in \
                self._build_watches.items():
            pending_buildings.append(building)
            w, h = size
            for dy in range(h):
                for dx in range(w):
                    pending_cells.add((anchor[0] + dx, anchor[1] + dy))
        return pending_cells, pending_buildings

    def _busy_builder_ids(self) -> set[int]:
        """Builders already committed to a submitted site.

        While a builder walks to its site the observation reports the order
        as ``move``, so ``action_mapping`` cannot tell it apart from an idle
        builder; without this set one builder was sent to three extractor
        sites within two seconds at match start and no site was finished.
        """
        busy: set[int] = set()
        for watch in self._build_watches.values():
            busy.update(int(unit_id) for unit_id in watch[3])
        return busy

    def _watch_build(self, action, obs) -> None:
        """Remember a submitted build until its footprint shows up on the map."""
        footprint = action.get("footprint") or {}
        try:
            w = int(footprint.get("w", 1))
            h = int(footprint.get("h", 1))
            anchor = (int(action["x"]), int(action["y"]))
        except (KeyError, TypeError, ValueError):
            return
        if anchor in self._build_watches:
            # A repeated submission (the dedupe window expired) must not reset
            # the clock, or a refused site would never time out.
            return
        if any((anchor[0] + dx, anchor[1] + dy) in self._blocked_cells
               for dy in range(h) for dx in range(w)):
            # A cell that is currently blocked is not a real site; watching it
            # again would refresh the block every minute.
            return
        builder_ids = tuple(int(unit_id) for unit_id in action.get("builder_ids") or ())
        points = {unit.unit_id: unit.point for unit in obs.own
                  if getattr(unit, "point", None) is not None}
        distances = [max(abs(points[uid].x - anchor[0]),
                         abs(points[uid].y - anchor[1]))
                     for uid in builder_ids if uid in points]
        nearest = min(distances, default=0)
        allowance = BUILD_SETTLE_BASE_S + nearest * BUILD_SECONDS_PER_CELL
        self._build_watches[anchor] = (
            float(obs.game_s), str(action.get("building")), (max(1, w), max(1, h)),
            builder_ids, allowance, float(obs.game_s), nearest)

    def _expire_blocked(self, game_s: float) -> None:
        """Forget blocked cells after a while so a freed pool is retried."""
        if not self._blocked_at:
            return
        expired = [cell for cell, when in self._blocked_at.items()
                   if game_s - when >= BLOCKED_TTL_S]
        for cell in expired:
            del self._blocked_at[cell]
            if cell not in self._perma_blocked:
                self._blocked_cells.discard(cell)

    def _strike_far_site(self, anchor, cells, game_s: float) -> None:
        """Count far-site failures; the second one blocks it for the match.

        远矿两次失败基本就是被雾里的敌方采矿器占了（客户端只能等游戏拒绝），
        再按 90 秒周期重试只会不断折损建造者。锚点会随矿格/障碍漂移一两格，
        所以按 6 格桶累计；第二次失败把锚点周围 7x7 全按死，避免同一矿池
        换个相邻格子继续送兵（show60 的 (52,49) 整局被重试 10 次）。
        """
        bucket = ("far", int(anchor[0]) // 6, int(anchor[1]) // 6)
        strikes = self._site_strikes.get(bucket, 0) + 1
        self._site_strikes[bucket] = strikes
        if strikes < 2:
            return
        blocked = {(anchor[0] + dx, anchor[1] + dy)
                   for dy in range(-3, 4) for dx in range(-3, 4)}
        for cell in set(cells) | blocked:
            self._perma_blocked.add(cell)
            self._blocked_cells.add(cell)
            self._blocked_at.pop(cell, None)

    def _check_build_watches(self, obs) -> None:
        """Block sites whose placed building never appeared."""
        self._expire_blocked(float(obs.game_s))
        if not self._build_watches:
            return
        occupied = _owned_cells(obs.own)
        alive = {unit.unit_id for unit in obs.own}
        for anchor, (submitted, building, size, builder_ids, allowance,
                     first_submitted, best_nearest) in list(self._build_watches.items()):
            w, h = size
            cells = {(anchor[0] + dx, anchor[1] + dy)
                     for dy in range(h) for dx in range(w)}
            if cells & occupied:
                del self._build_watches[anchor]
                continue
            if builder_ids and not (set(builder_ids) & alive):
                # The builders died before they could place anything.  For a
                # nearby site that is just bad luck (the site is fine); for a
                # far site it is the pool being held by an invisible enemy
                # extractor - 1v1za sent a builder to the 39-cell pool every
                # ~20 s from 190 s to 440 s and lost all of them without ever
                # blocking the cell, so the economy never moved on.
                del self._build_watches[anchor]
                centre = _own_command_center(obs.own)
                water_building = "seafactory" in str(building).lower()
                if centre is not None and not water_building:
                    dx = anchor[0] - centre[0]
                    dy = anchor[1] - centre[1]
                    if dx * dx + dy * dy > FAR_SITE_CELLS ** 2:
                        for cell in cells:
                            self._blocked_at[cell] = float(obs.game_s)
                            self._blocked_cells.add(cell)
                        self._strike_far_site(anchor, cells,
                                              float(obs.game_s))
                        self._print(
                            f"build site {anchor} {building}: builders died "
                            f"far from base; blocking {len(cells)} cell(s)")
                continue
            if float(obs.game_s) - submitted >= allowance:
                # The settle allowance is an estimate and the builder may still
                # be walking (it can be busy with an earlier site).  Only a
                # builder that has arrived places nothing; anything farther
                # than a few cells gets a fresh walk estimate instead of a
                # 90 s block, which would cost the pool.
                nearest = None
                now_points = {unit.unit_id: unit.point for unit in obs.own
                              if getattr(unit, "point", None) is not None}
                for uid in builder_ids:
                    point = now_points.get(uid)
                    if point is None:
                        continue
                    distance = max(abs(point.x - anchor[0]),
                                   abs(point.y - anchor[1]))
                    if nearest is None or distance < nearest:
                        nearest = distance
                if (nearest is not None and nearest > 3.0
                        and nearest < best_nearest - 1.0
                        and float(obs.game_s) - first_submitted < BUILD_MAX_WAIT_S):
                    # The builder is closing on the site: it is genuinely on
                    # its way, so extend the walk estimate.  Requiring the
                    # distance to shrink is what stops a phantom watch (a
                    # builder that never walks toward a refused anchor, e.g.
                    # the (83,78) turret in show8-r23 that was ordered every
                    # 25 s) from being extended to the 60 s cap forever and
                    # keeping the only builder marked "busy".
                    walk = BUILD_SETTLE_BASE_S + nearest * BUILD_SECONDS_PER_CELL
                    self._build_watches[anchor] = (
                        float(obs.game_s), building, size, builder_ids, walk,
                        first_submitted, nearest)
                    continue
                when = float(obs.game_s)
                centre = _own_command_center(obs.own)
                far_site = False
                water_building = "seafactory" in str(building).lower()
                if centre is not None:
                    dx = anchor[0] - centre[0]
                    dy = anchor[1] - centre[1]
                    far_site = dx * dx + dy * dy > FAR_SITE_CELLS ** 2
                    if not far_site:
                        # Home pool: the income floor, retry much sooner.
                        when -= max(0.0, BLOCKED_TTL_S - NEAR_SITE_BLOCK_TTL_S)
                for cell in cells:
                    self._blocked_at[cell] = when
                    self._blocked_cells.add(cell)
                if far_site and not water_building:
                    self._strike_far_site(anchor, cells, float(obs.game_s))
                elif (not water_building
                      and "extractor" not in str(building).lower()
                      and not _enemy_near_rect(obs.enemies, anchor, size, 2.0)):
                    # 近处非矿建筑（空厂/机厂/制造器/塔）的工地被游戏拒绝，
                    # 多半是客户端看不见的障碍/规则；25 秒后又在同一个“最近”
                    # 锚点重下，show59 里 (91,83) airFactory 每局都这样失败，
                    # 建造者白跑、钱一直攒着。两次失败就把这几格按死，让
                    # 选址器换下一个候选点。采矿器例外：家门口的矿池是收入
                    # 底线，必须继续快速重试（见 NEAR_SITE_BLOCK_TTL_S）；敌人
                    # 就在工地边上时也属于暂时性拒绝，只按普通 TTL 重试。
                    strikes = self._site_strikes.get(anchor, 0) + 1
                    self._site_strikes[anchor] = strikes
                    if strikes >= 2:
                        for cell in cells:
                            self._perma_blocked.add(cell)
                            self._blocked_cells.add(cell)
                            self._blocked_at.pop(cell, None)
                del self._build_watches[anchor]
                self._print(f"build site {anchor} {building} was refused; "
                            f"blocking {len(cells)} cell(s)")

    def _remember_enemy(self, obs) -> None:
        """Keep the most useful last-known enemy position (building first)."""
        for unit in obs.enemies:
            if getattr(unit, "building", False):
                self._enemy_hint = (int(unit.point.x), int(unit.point.y))
                return
        for unit in obs.enemies:
            point = getattr(unit, "point", None)
            if point is not None:
                self._enemy_hint = (int(point.x), int(point.y))
                return

    # -------------------------------------------------------------- state
    def _map_data(self):
        link = getattr(self.pilot, "link", None)
        return getattr(link, "map_data", None)

    @staticmethod
    def _deconflict_moves(actions) -> list:
        """同一 tick 每个单位只保留一条 move，单单位撤退指令优先。"""
        moves = [index for index, action in enumerate(actions)
                 if isinstance(action, Mapping) and action.get("kind") == "move"]
        if len(moves) < 2:
            return actions
        owner: dict[int, int] = {}
        for index in moves:  # 后发的整队指令覆盖先发的
            for unit_id in actions[index].get("unit_ids", ()):
                owner[int(unit_id)] = index
        for index in moves:  # 单单位指令（撤退）压过整队指令
            ids = [int(unit_id) for unit_id in actions[index].get("unit_ids", ())]
            if len(ids) == 1:
                owner[ids[0]] = index
        kept: dict[int, list[int]] = {index: [] for index in moves}
        for unit_id, index in owner.items():
            kept[index].append(unit_id)
        original = {
            frozenset(int(u) for u in actions[index].get("unit_ids", ())): index
            for index in moves
        }
        result: list = []
        for index, action in enumerate(actions):
            if index in kept:
                ids = sorted(kept[index])
                if ids:
                    result.append(dict(action, unit_ids=ids))
                continue
            if isinstance(action, Mapping) and action.get("kind") == "delegate":
                paired = original.get(
                    frozenset(int(u) for u in action.get("unit_ids", ())))
                if paired is not None:
                    ids = sorted(kept[paired])
                    if ids:
                        result.append(dict(action, unit_ids=ids))
                    continue
            result.append(action)
        return result

    def _is_duplicate(self, key, game_s: float, action=None) -> bool:
        window = self.dedupe_window_s
        if key and key[0] == "upgrade":
            window = max(window, UPGRADE_DEDUPE_WINDOW_S)
        elif key and key[0] == "move" and action is not None:
            # 目标点变了（>1 格）照样立刻重发，只有原地不动的编队才被吞掉。
            return self._move_is_duplicate(key, action, game_s,
                                           window * self.dedupe_scale)
        previous = self._recent.get(key)
        if previous is not None:
            delta = game_s - previous
            if 0.0 <= delta < window:
                return True
        self._recent[key] = game_s
        if len(self._recent) > 4096:  # 长局里单位集合不断变化，顺手清掉过期键
            keep = max(window, UPGRADE_DEDUPE_WINDOW_S)
            self._recent = {
                item: value for item, value in self._recent.items()
                if 0.0 <= game_s - value < keep
            }
        return False

    def _move_is_duplicate(self, key, action, game_s: float,
                           window: float) -> bool:
        # 旧的 4 格桶会把 1-4 格的目标调整吞掉整个窗口，撤退点变了也不重发。
        target = (int(action["x"]), int(action["y"]))
        previous = self._move_targets.get(key)
        if previous is not None:
            when, px, py = previous
            if (0.0 <= game_s - when < window
                    and max(abs(target[0] - px), abs(target[1] - py)) <= 1):
                return True
        self._move_targets[key] = (game_s, target[0], target[1])
        if len(self._move_targets) > 512:
            keep = max(60.0, window)
            self._move_targets = {
                item: value for item, value in self._move_targets.items()
                if game_s - value[0] < keep
            }
        return False

    def _forget_key(self, key) -> None:
        """让失败的指令下一 tick 立即重试，而不是被去重窗口卡住。"""
        if key is None:
            return
        self._recent.pop(key, None)
        self._move_targets.pop(key, None)

    # ----------------------------------------------------------- execute
    def _live_ids(self) -> set[int] | None:
        """Units that still exist right now; ``None`` if the read failed."""
        try:
            return {unit.unit_id for unit in self.pilot.observe(timeout_s=5.0).own}
        except Exception:
            return None

    def _execute(self, action: Mapping[str, Any], obs, key=None) -> dict[str, Any]:
        kind = action.get("kind")
        if self.dry_run:
            return {"kind": kind, "request_id": None, "dry_run": True}

        # Between planning and submission a unit may have died: drop those ids
        # instead of letting the whole command fail with "unit is missing".
        live = self._live_ids()
        if live is not None:
            if kind == "build":
                action = dict(action, builder_ids=[
                    i for i in action["builder_ids"] if i in live])
            elif kind == "upgrade":
                if action["target_unit_id"] not in live:
                    self._forget_key(key)
                    return {"kind": kind, "skipped": "unit_gone"}
            elif kind == "train":
                if action["factory"] not in live:
                    self._forget_key(key)
                    return {"kind": kind, "skipped": "unit_gone"}
            elif kind in ("delegate", "move", "act", "board"):
                action = dict(action, unit_ids=[
                    i for i in action["unit_ids"] if i in live])
                if kind == "board" and action["target_unit_id"] not in live:
                    self._forget_key(key)
                    return {"kind": kind, "skipped": "unit_gone"}
            if kind in ("build", "delegate", "move", "act", "board") and not action.get(
                    "builder_ids" if kind == "build" else "unit_ids"):
                self._forget_key(key)
                return {"kind": kind, "skipped": "units_gone"}

        try:
            if kind == "build":
                result = self.pilot.build(
                    action["builder_ids"], action["building"],
                    action["x"], action["y"],
                    action=action.get("action"),
                    footprint=action.get("footprint"),
                    wait=False,
                    skip_missing=True,
                )
                # Only watch after the command channel accepted the submission.
                self._watch_build(action, obs)
            elif kind == "upgrade":
                result = self.pilot.upgrade(
                    action["target_unit_id"], action["building"],
                    action=action.get("action"),
                    wait=False,
                )
            elif kind == "train":
                result = self.pilot.train(
                    action["factory"], action["unit_type"],
                    action=action.get("action"),
                    wait=False,
                )
            elif kind == "delegate":
                result = self.pilot.delegate(action["unit_ids"], wait=False,
                                             skip_missing=True)
            elif kind == "move":
                result = self.pilot.move(
                    action["unit_ids"], action["x"], action["y"], wait=False,
                    skip_missing=True,
                )
            elif kind == "act":
                result = self.pilot.act(
                    action["unit_ids"], str(action["action"]),
                    x=action.get("x"), y=action.get("y"),
                    target_unit_id=action.get("target_unit_id"),
                    wait=False, skip_missing=True,
                )
            elif kind == "board":
                result = self.pilot.board(
                    action["unit_ids"], int(action["target_unit_id"]),
                    wait=False, skip_missing=True,
                )
            else:
                return {"kind": kind, "error": f"unsupported action kind: {kind!r}"}
        except Exception as exc:  # validation errors; keep the loop alive
            receipt = getattr(exc, "receipt", None)
            if receipt is not None:
                return self._receipt_record_for(kind, receipt, key)
            self._forget_key(key)
            self._print(f"{kind} failed: {exc}")
            return {"kind": kind, "request_id": None, "error": str(exc)}

        if isinstance(result, str):
            # Real Pilot: fire and forget.  The receipt is collected on a later
            # tick, so a slow confirmation (up to 2 game seconds) never stalls
            # the decision loop or the bot's reaction time.
            self._pending[result] = (kind, key)
            # 丢掉的指令永远不会有回执；不清理的话每帧遍历的 pending 会
            # 涨到几万条。
            if len(self._pending) > 20000:
                for stale in list(self._pending)[:5000]:
                    self._pending.pop(stale, None)
            record = {"kind": kind, "request_id": result, "pending": True}
            delegations = [
                _receipt_record(item)
                for item in (getattr(self.pilot, "last_delegation", None) or ())
            ]
            if delegations:
                record["delegations"] = delegations
            return record

        record = self._receipt_record_for(kind, result, key)
        delegations = [
            _receipt_record(item)
            for item in (getattr(self.pilot, "last_delegation", None) or ())
        ]
        if delegations:
            record["delegations"] = delegations
        return record

    def _receipt_record_for(self, kind: str, receipt, key=None) -> dict[str, Any]:
        stage = getattr(receipt, "stage", None)
        stage_value = getattr(stage, "value", stage)
        detail = getattr(receipt, "detail", None) or {}
        record: dict[str, Any] = {
            "kind": kind,
            "request_id": getattr(receipt, "request_id", None),
            "receipt": _receipt_record(receipt),
        }
        if stage_value == "failed":
            reason = str(detail.get("reason") or "")
            if reason.startswith("unit is missing, dead, not orderable"):
                # A planned unit died before the order reached the game.
                record["skipped"] = "unit_died"
                # 被拒的指令不占用去重窗口，下一 tick 立即用剩余单位重发。
                self._forget_key(key)
                self._print(f"{kind} skipped: unit died before submission")
            elif detail.get("command_submitted") and detail.get(
                    "error") == "acceptance_unconfirmed":
                # The order reached the game; the agent's 2s confirmation
                # window was too short to verify it.  Not a rejection.
                record["unconfirmed"] = True
                self._print(f"{kind} submitted, not yet confirmed")
            else:
                record["error"] = str(detail or "failed")
                self._forget_key(key)
                self._print(f"{kind} failed: {detail}")
        return record

    def _drain_receipts(self) -> None:
        """Write receipts that arrived for commands sent on earlier ticks."""
        link = getattr(self.pilot, "link", None)
        receipts = getattr(link, "receipts", None) or {}
        for request_id in list(self._pending):
            receipt = receipts.get(request_id)
            if receipt is None:
                continue
            stage = getattr(receipt, "stage", None)
            if getattr(stage, "value", stage) == "received":
                # The agent first acknowledges the request, then reports the
                # real outcome (accepted/failed).  Do not drop the id yet, or
                # the final receipt would never be logged.
                continue
            kind, key = self._pending.pop(request_id)
            record = self._receipt_record_for(kind, receipt, key)
            record["event"] = "receipt"
            record["ts"] = datetime.now().isoformat(timespec="seconds")
            self._write_log(record)

    # ----------------------------------------------------------- logging
    def _write_log(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, default=str)
        self._log_handle.write(line + "\n")
        self._log_writes += 1
        # tick 摘要是每帧一条，见到就 flush；其余按 128 条一批。
        if record.get("tick_ms") is not None or self._log_writes % 128 == 0:
            self._log_handle.flush()

    def close(self) -> None:
        try:
            self._log_handle.flush()
            self._log_handle.close()
        except Exception:
            pass

    def _log_record(self, obs, econ: int, army: int, actions, commands, skipped,
                    features=None, produce=None) -> dict:
        record = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "game_s": int(obs.game_s),
            "match_id": obs.match_id,
            "seq": int(obs.seq),
            "econ": int(econ),
            "army": int(army),
            "dry_run": self.dry_run,
            "actions": list(actions),
            "commands": commands,
            "skipped": skipped,
        }
        if produce is not None:
            record["produce"] = int(produce)
        own = tuple(getattr(obs, "own", None) or ())
        # Why a building request produced nothing: funds and builder state at
        # the moment the decision was translated.
        record["obs"] = {
            "funds": round(float(getattr(obs, "funds", 0.0) or 0.0), 1),
            "buildings": sum(1 for unit in own
                             if getattr(unit, "building", False)),
            "builders": sum(1 for unit in own
                            if not getattr(unit, "building", False)
                            and getattr(unit, "domain", "") == "build"),
            "idle_builders": sum(1 for unit in own
                                 if not getattr(unit, "building", False)
                                 and getattr(unit, "domain", "") == "build"
                                 and getattr(unit, "action", "idle")
                                 not in ("build", "repair")),
            "enemies": len(getattr(obs, "enemies", None) or ()),
        }
        if features is not None:
            # Distillation data: the exact policy input plus the action the
            # teacher (LLM commander) derived.  Rounded to keep logs small.
            record["features"] = {
                "scalars": [round(float(v), 4) for v in features["scalars"]],
                "grid": [[[round(float(v), 3) for v in row] for row in plane]
                         for plane in features["grid"]],
            }
        return record

    # ---------------------------------------------------------------- tick
    def _await_fresh_observation(self, timeout_s: float = 1.0) -> bool:
        """interval 0 = one decision per game frame: wait for the next snapshot.

        100x 速度下 agent 几乎每帧推一次快照；没有这道门，循环只会在同一帧
        上反复规划、空转 CPU。超时返回 False（比赛暂停时不做重复决策）。
        """
        link = getattr(self.pilot, "link", None)
        store = getattr(link, "observations", None)
        if store is None:
            return True
        deadline = self._clock() + timeout_s
        while self._clock() < deadline:
            latest = store.latest
            if latest is None:
                return True
            if (latest.match_id != self._match_id
                    or latest.seq != self._last_decision_seq):
                return True
            link.wait_for_update(0.05)
        return False

    def tick(self) -> dict[str, Any] | None:
        """Run exactly one decision cycle.  Returns the logged record."""
        tick_started = self._clock()
        self._hot_reload()
        self._drain_receipts()
        # 每帧推理：interval 0 时同一快照只决策一次，等 agent 推来下一帧。
        if self.interval <= 0 and not self._await_fresh_observation():
            return None
        try:
            obs = self.pilot.observe(timeout_s=self.observe_timeout_s)
        except Exception as exc:
            self._print(f"no observation ({exc}); waiting")
            return None
        if obs is None:
            self._print("no observation; waiting")
            return None
        self._last_decision_seq = obs.seq

        if obs.match_id != self._match_id:
            self._match_id = obs.match_id
            self._recent.clear()
            self._move_targets.clear()
            self._enemy_hint = None
            self._enemy_memory.clear()
            self._blocked_cells.clear()
            self._blocked_at.clear()
            self._site_strikes.clear()
            self._perma_blocked.clear()
            self._build_watches.clear()
            self._last_stance = None
            self._pending_stance = None
            # 新局重新采样，别把上一局的开局停顿带进倍速控制。
            self._speed_samples.clear()
            self._last_decision_game_s = None
        self._remember_enemy(obs)
        self._check_build_watches(obs)

        if not obs.own:
            self._print(
                f"no own units in match {obs.match_id} at game_s {obs.game_s}; waiting"
            )
            return None

        map_data = self._map_data()
        if map_data is None:
            self._print("map data not available yet; waiting")
            return None
        report = (obs.match_id, len(map_data.get("rows") or ()),
                  len(map_data.get("resources") or ()))
        if getattr(self, "_map_report", None) != report:
            self._map_report = report
            self._print(
                f"map {map_data.get('width')}x{map_data.get('height')}"
                f" rows={report[1]} resources={report[2]}")

        features = featurize_observation(obs, map_data, enemy_memory=self._enemy_memory)
        produce = None

        try:
            if self.commander is not None:
                # The model is the only policy here: it publishes a directive
                # from its own reasoning, the tick just executes the goals.
                from .action_mapping import _air_threat, free_extractor_sites
                pending_cells, _pending_kinds = self._pending_sites()
                free_sites = free_extractor_sites(obs, map_data,
                                                  self._blocked_cells,
                                                  pending_cells)
                self.commander.observe(obs, map_data, extra={
                    "resources_total": len(map_data.get("resources") or ()),
                    "free_extractor_sites": free_sites,
                })
                directive = self.commander.directive()
                if directive is None:
                    self._print("waiting for the first model directive")
                    return None
                from .llm_directive import goal_step
                counts, aa_hulls = commander_counts(obs)
                extractor_cap = None
                if free_sites is not None:
                    extractor_cap = counts["extractor"] + int(free_sites)
                econ, army = goal_step(
                    directive, counts, float(obs.game_s),
                    air_threat=_air_threat(obs.enemies), aa_hulls=aa_hulls,
                    extractor_cap=extractor_cap)
                if directive.expired(float(obs.game_s)):
                    # The 17 s teacher call can outlive the directive; keep
                    # executing it, but report once per directive instead of
                    # flooding the loop (observed: every tick).
                    if getattr(self, "_expired_notice", None) != \
                            directive.valid_until_game_s:
                        self._expired_notice = directive.valid_until_game_s
                        self._print(
                            f"directive expired at "
                            f"{directive.valid_until_game_s:.0f}s; still "
                            "executing it while a refresh is in flight")
            elif self.scripted is not None:
                # The macro cannot see the map's free pool cells by itself;
                # hand it the count so "build another extractor" stops being
                # chosen long after every pool is taken (1v1zo).
                from .action_mapping import free_extractor_sites
                pending_cells, _pending_kinds = self._pending_sites()
                sites = free_extractor_sites(obs, map_data,
                                             self._blocked_cells,
                                             pending_cells)
                econ, army = self.scripted.act(
                    obs, map_data, free_extractor_sites=sites)
            else:
                picked = self._get_policy()(features)
                if len(picked) == 3:
                    econ, army, produce = picked
                else:
                    econ, army = picked
                army = self._stable_stance(int(army))
        except Exception as exc:
            self._print(f"policy failed ({exc}); waiting")
            return None

        try:
            actions = self._plan(features, map_data, int(econ), int(army), obs,
                                 produce=None if produce is None else int(produce))
        except Exception as exc:
            self._print(f"planner failed ({exc}); waiting")
            return None

        if not actions and not getattr(self, "_idle_report", None):
            self._idle_report = obs.match_id
            self._print("no actions; builders:")
            for unit in obs.own:
                if getattr(unit, "building", False):
                    continue
                builds = [
                    (detail.get("target_type"), detail.get("available"))
                    for detail in (getattr(unit, "action_details", None) or ())
                    if isinstance(detail, Mapping) and detail.get("building")]
                self._print(f"  {unit.type} domain={unit.domain} builds={builds[:8]}")
            try:
                from . import action_mapping as am
                pending_cells, pending_kinds = self._pending_sites()
                builders = am._builders(obs.own)
                cmd = am._build_command(
                    "extractor", obs.own, obs.enemies, map_data,
                    air_threat=False, allowed_builders=builders,
                    blocked_cells=set(), early_quiet=True,
                    credits=float(getattr(obs, "funds", 0.0) or 0.0))
                self._print(
                    "  diag read_map=%s builders=%d idle=%d free_sites=%s "
                    "centre=%s econ_build=%s pending=%s kinds=%s extractor_cmd=%s"
                    % (
                        am._read_map(map_data) is not None,
                        len(builders),
                        len(am._idle_builders(builders)),
                        am.free_extractor_sites(obs, map_data),
                        am._own_command_center(obs.own) is not None,
                        int(econ) in am._BUILD_ACTIONS,
                        len(pending_cells or ()), sorted(pending_kinds or ()),
                        None if cmd is None else (cmd.get("x"), cmd.get("y"))))
            except Exception as exc:
                self._print(f"  diag failed: {exc!r}")

        actions = self._deconflict_moves(list(actions))
        commands: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        game_s = float(obs.game_s)
        prepared: list[tuple] = []
        for action in actions:
            if not isinstance(action, Mapping):
                commands.append({"request_id": None,
                                 "error": f"planner returned non-mapping: {action!r}"})
                continue
            try:
                key = action_key(action)
            except Exception as exc:
                commands.append({"kind": action.get("kind"), "request_id": None,
                                 "error": f"invalid action: {exc}"})
                continue
            duplicate = (key is not None and not self.dry_run
                         and self._is_duplicate(key, game_s, action))
            prepared.append((action, key, duplicate))
        # delegate 与 move 成对：move 被去重跳过时 delegate 也跳过，
        # 并把 delegate 的键清掉，保证下一次真正移动前一定重新授权。
        for index, (action, key, duplicate) in enumerate(prepared):
            if duplicate or action.get("kind") != "delegate":
                continue
            ids = frozenset(int(u) for u in action.get("unit_ids", ()))
            for candidate, _key, move_duplicate in prepared[index + 1:]:
                if candidate.get("kind") != "move":
                    continue
                if frozenset(int(u) for u in candidate.get("unit_ids", ())) == ids:
                    if move_duplicate:
                        prepared[index] = (action, key, True)
                        self._forget_key(key)
                    break
        for action, key, duplicate in prepared:
            if duplicate:
                skipped.append({"action": dict(action), "reason": "duplicate"})
                continue
            if (action.get("kind") in ("delegate", "move")
                    and self._clock() - tick_started > 2.0):
                # 规划拖了 2 真实秒以上，移动指令已经过期（100x 下 200+ 游戏秒）。
                # 继续发只会被引擎判 expired，还把命令队列堵死。
                skipped.append({"action": dict(action), "reason": "stale_plan"})
                continue
            commands.append(self._execute(action, obs, key))

        record = self._log_record(obs, econ, army, actions, commands, skipped,
                                  features=features if self.commander is not None
                                  else None, produce=produce)
        record["tick_ms"] = round((self._clock() - tick_started) * 1000.0, 1)
        self._write_log(record)
        self._auto_speed_step(obs.game_s)
        return record

    # ----------------------------------------------------------------- run
    def run(self, max_cycles: int | None = None) -> None:
        """Loop until interrupted, ``max_cycles`` or ``max_minutes``."""
        if self.commander is not None:
            self._print("using the LLM commander (asynchronous directives)")
        elif self.scripted is None:
            try:
                self._get_policy()
            except Exception as exc:
                self._print(f"cannot load policy: {exc}")
                return
        else:
            self._print(f"using scripted macro policy: {self.scripted.name}")

        started = self._clock()
        deadline = started
        cycles = 0
        try:
            while max_cycles is None or cycles < max_cycles:
                if self.max_minutes and (self._clock() - started) >= self.max_minutes * 60.0:
                    self._print("max-minutes reached; stopping")
                    break
                self.tick()
                cycles += 1
                if self.interval <= 0:
                    continue
                deadline += self.interval
                now = self._clock()
                while deadline <= now:  # a slow decision must not build a backlog
                    deadline += self.interval
                remaining = deadline - self._clock()
                if remaining > 0:
                    self._sleep(remaining)
        except KeyboardInterrupt:
            self._print("interrupted; exiting")


# -------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bridge.bot_runner",
        description="Run the macro policy in a fast decision loop (default 0.5s).",
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT,
                        help=f"default {DEFAULT_CHECKPOINT}; falls back to "
                             f"{FALLBACK_CHECKPOINT} when missing")
    parser.add_argument("--scripted", choices=("swarm",), default=None,
                        help="use a hand-written macro policy instead of the "
                             "checkpoint (baseline for real-game debugging)")
    parser.add_argument("--commander", choices=("llm",), default=None,
                        help="let the LLM commander decide (asynchronous "
                             "directives); replaces checkpoint and macro")
    parser.add_argument("--llm-model", default=None,
                        help="override the commander model id")
    parser.add_argument("--llm-refresh", type=float, default=6.0,
                        help="seconds between commander refreshes")
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL,
                        help="seconds between decisions (default 0.5; 2.0 matches the training cadence)")
    parser.add_argument("--dry-run", action="store_true",
                        help="plan and log, but send no commands")
    parser.add_argument("--log-dir", default=DEFAULT_LOG_DIR)
    parser.add_argument("--record-dir", default=None,
                        help="also record the raw agent stream (NDJSON) into this "
                             "directory for offline training")
    parser.add_argument("--max-minutes", type=float, default=0.0,
                        help="stop after this many minutes; 0 = unlimited")
    parser.add_argument("--explore", type=float, default=0.0,
                        help="fraction of build/train decisions that leave the "
                             "most likely action for the 2nd..k-th choice "
                             "(0 = pure sampling from the policy)")
    parser.add_argument("--top-k", type=int, default=2,
                        help="candidate pool for --explore")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="softmax temperature for the macro heads")
    parser.add_argument("--seed", type=int, default=None,
                        help="seed for the decision sampler (repeatable runs)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from .pilot_api import Pilot
    from .rts.game_link import GameLink

    record_path = None
    if args.record_dir:
        os.makedirs(args.record_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        record_path = os.path.join(args.record_dir, f"session-{stamp}.jsonl")

    link = GameLink(host=args.host, port=args.port, record_path=record_path)
    pilot = Pilot(link=link)
    try:
        pilot.start()
    except Exception as exc:
        print(f"cannot connect to {args.host}:{args.port}: {exc}")
        link.stop()
        return 1

    commander = None
    if args.commander == "llm":
        from .llm_commander import LlmCommander
        commander = LlmCommander(model=args.llm_model,
                                 refresh_s=args.llm_refresh)
        try:
            commander.start()
        except Exception as exc:
            print(f"cannot start the commander: {exc}")
            link.stop()
            return 1
        print(f"commander: {commander.model} every {commander.refresh_s:.1f}s "
              f"at {commander.base_url}")

    runner = BotRunner(
        pilot,
        interval=args.interval,
        dry_run=args.dry_run,
        log_dir=args.log_dir,
        checkpoint=args.checkpoint,
        scripted=args.scripted,
        commander=commander,
        temperature=args.temperature,
        explore=args.explore,
        top_k=args.top_k,
        seed=args.seed,
        max_minutes=args.max_minutes,
    )
    print(f"logging decisions to {runner.log_path}")
    if record_path:
        print(f"recording raw stream to {record_path}")
    try:
        runner.run()
    except KeyboardInterrupt:
        print("interrupted; exiting")
    finally:
        if commander is not None:
            commander.stop()
        link.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
