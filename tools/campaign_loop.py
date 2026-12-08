"""Play campaign missions back to back with the learned policy.

Every match is recorded as the raw agent NDJSON (ready for ``rl.real_bc``),
so the loop turns real games into training data without any manual clicking:

    python tools/campaign_loop.py --port 41236 --admin-dir agent/logs-bot \
        --matches 5 --record-dir rl/runs/campaign-live

The loop starts one mission through the admin file channel, drives the bot
with :class:`bridge.bot_runner.BotRunner`, and when the match stops producing
snapshots it dismisses the result popup and starts the next mission.  It never
speeds a match up: a game ends only when the game itself ends it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bridge.bot_runner import BotRunner, DEFAULT_CHECKPOINT  # noqa: E402
from bridge.pilot_api import Pilot  # noqa: E402
from bridge.rts.game_link import GameLink  # noqa: E402

CENSUS_PERIOD_S = 10.0


def parse_teams(value):
    """``"0,1"`` / ``"1"`` -> ``[0, 1]`` / ``[1]`` (sorted, no duplicates)."""
    teams = set()
    for part in str(value).replace(",", " ").split():
        try:
            teams.add(int(part))
        except ValueError:
            raise argparse.ArgumentTypeError(f"bad team id: {part!r}")
    if not teams:
        raise argparse.ArgumentTypeError("no team id given")
    return sorted(teams)

def skirmish_request(skirmish: str, teams: int | None = None) -> str:
    """Build the admin request for ``--skirmish``.

    ``teams`` maps to the lobby's ``aiTeams`` option (1 "vs all", 2 "1 ally vs
    all", 3 "2 allies vs all", 4 "3 allies vs all", 5 "free for all").  With
    ``teams=N`` the built-in AI count must be ``2 * (N - 1) + 1`` so both
    sides field the same number of players: 3 AIs + teams=2 is a fair 2v2,
    5 AIs + teams=3 a fair 3v3.
    """
    label = str(skirmish).strip()
    if not teams or teams == 1:
        return f"startskirmish {label}"
    if teams not in (2, 3, 4):
        raise ValueError(f"teams must be 2, 3 or 4, got {teams}")
    try:
        ai_count = int(label.split()[0])
    except (IndexError, ValueError):
        raise ValueError(f"cannot read the AI count from {label!r}")
    wanted = 2 * (teams - 1) + 1
    if ai_count != wanted:
        raise ValueError(
            f"teams={teams} needs {wanted} AIs to be balanced, got {ai_count}")
    return f"startskirmish {label} teams={teams}"


def _skirmish_prefix(skirmish: str) -> str:
    """``"<ai> <difficulty>"``; drops a map path already present in the value."""
    text = str(skirmish).strip()
    at = text.find("maps/")
    return text[:at].strip() if at >= 0 else text


def skirmish_label(skirmish: str, teams: int | None = None,
                   map_path: str | None = None) -> str:
    """The match label, with ``map_path`` replacing any map in ``skirmish``.

    ``--map-pool`` passes one rotation entry here; without ``map_path`` the
    value is used as-is, so the no-pool behaviour is exactly the old one.
    """
    if map_path is None:
        label = str(skirmish).strip()
    else:
        label = f"{_skirmish_prefix(skirmish)} {map_path}".strip()
    if teams:
        label = f"{label} teams={teams}"
    return label


def parse_map_pool(value: str) -> list[str]:
    """``"maps/a.tmx,maps/b.tmx"`` -> list; empty or unknown maps raise."""
    maps = [part.strip() for part in str(value).split(",")]
    for map_path in maps:
        if not map_path:
            raise ValueError("empty map in --map-pool")
        if not map_path.startswith("maps/"):
            raise ValueError(
                f"unknown map {map_path!r} (a map path starts with 'maps/')")
    return maps


def pick_map(pool: list[str], played: int) -> str:
    """Round-robin the pool: match ``played`` uses ``pool[played % len(pool)]``."""
    return pool[played % len(pool)]


MISSIONS = [
    "maps/normal/l010;[demo]mission_1__-__Dividing_River.tmx",
    "maps/normal/l020;mission_2__-__Icy_Assault.tmx",
    "maps/normal/l030;[demo]mission_3__-__Crossfire.tmx",
    "maps/normal/l040;mission_4__-__Sneak_Attack.tmx",
    "maps/normal/l050;mission_5__-__Desert_Base.tmx",
]


def admin(admin_dir: Path, request: str, timeout_s: float = 8.0) -> str:
    """Send one admin request and return the flattened status line.

    Both answers count as completion: ``AI_TAKEOVER ok ...`` and
    ``AI_TAKEOVER error ... reason=...``.  The error line used to be ignored,
    so a refused request (for example a takeover that is still active in the
    previous match) looked like a dead game thread and only surfaced as a
    15-second timeout with no reason.
    """
    with _ADMIN_LOCK:
        return _admin_locked(admin_dir, request, timeout_s)


def _admin_locked(admin_dir: Path, request: str, timeout_s: float) -> str:
    status_file = admin_dir / "ai-mode.status"
    before = status_file.read_text(encoding="utf-8", errors="replace") if status_file.exists() else ""
    sent_at = time.time()
    (admin_dir / "ai-mode.request").write_text(request, encoding="utf-8")
    deadline = sent_at + timeout_s
    while time.time() < deadline:
        time.sleep(0.1)
        if not status_file.exists():
            continue
        current = status_file.read_text(encoding="utf-8", errors="replace")
        if not current or "AI_TAKEOVER command=pending" in current:
            continue
        # An identical repeat (the same skirmish setup twice in a row) is a
        # real answer too: the game rewrites the file, so its mtime moves even
        # when the text does not.
        try:
            fresh = status_file.stat().st_mtime > sent_at
        except OSError:
            fresh = False
        if ((current != before or fresh)
                and request.split()[0] in current
                and ("AI_TAKEOVER ok" in current
                     or "AI_TAKEOVER failed" in current
                     or "AI_TAKEOVER error" in current)):
            return current.strip()
    raise TimeoutError(f"admin request did not complete: {request}")


class SpeedSetter:
    """把 ``speed`` 指令丢进后台线程，别让决策循环等游戏回执。"""

    def __init__(self, admin_dir: Path):
        self.admin_dir = admin_dir
        self._last: float | None = None
        self._lock = threading.Lock()

    def __call__(self, value: float) -> None:
        with self._lock:
            if self._last is not None and abs(value - self._last) < 0.5:
                return
            self._last = float(value)
        threading.Thread(target=self._run, args=(float(value),),
                         daemon=True).start()

    def _run(self, value: float) -> None:
        try:
            admin(self.admin_dir, f"speed {value:g}", timeout_s=4)
        except Exception as exc:
            print(f"  speed change failed: {exc}", flush=True)


# The game answers admin requests on its own UI thread.  A whole-map dump can
# block the campaign loop for over a real second; at 100x that is more than a
# hundred game-seconds during which the bot sends no commands (show59 recorded
# two ~150 game-s holes per match and the balance ballooned in each).  Studies
# and the victory census run on AdminPoller's thread instead; the decision loop
# only enqueues jobs and reads the win streak.  The lock serialises the shared
# request/status files.
_ADMIN_LOCK = threading.Lock()


class AdminPoller:
    """Background whole-map study/census poller (one job of each kind in flight)."""

    def __init__(self, admin_dir: Path, record_dir: str | None):
        self.admin_dir = admin_dir
        self.record_dir = record_dir
        self._cond = threading.Condition()
        self._study = None
        self._census = None
        self._won_streak = 0
        self._thread = threading.Thread(
            target=self._loop, name="admin-poller", daemon=True)
        self._thread.start()

    def submit_study(self, team: int, game_s: float, match_id: str,
                     want_intent: bool) -> None:
        with self._cond:
            self._study = (int(team), float(game_s), str(match_id),
                           bool(want_intent))
            self._cond.notify()

    def submit_census(self, game_s: float, match_id: str) -> None:
        with self._cond:
            self._census = (float(game_s), str(match_id))
            self._cond.notify()

    def won_streak(self) -> int:
        with self._cond:
            return self._won_streak

    def reset_won(self) -> None:
        with self._cond:
            self._won_streak = 0

    def _loop(self) -> None:
        while True:
            with self._cond:
                while self._study is None and self._census is None:
                    self._cond.wait()
                study = self._study
                self._study = None
                census = self._census
                self._census = None
            try:
                if census is not None:
                    self._census_job(census)
                if study is not None:
                    self._study_job(study)
            except Exception:
                pass

    def _study_job(self, job) -> None:
        team, game_s, match_id, want_intent = job
        units = poll_study(self.admin_dir, team)
        if units is not None and self.record_dir:
            row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "game_s": game_s, "match_id": match_id,
                   "team": team, "units": units}
            with open(os.path.join(self.record_dir, "ai-dump.jsonl"),
                      "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            if want_intent:
                intent = poll_study_intent(self.admin_dir, team)
                if intent:
                    intent_row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                  "game_s": game_s, "match_id": match_id,
                                  "team": team, "intent": intent}
                    with open(os.path.join(self.record_dir,
                                           "ai-intent.jsonl"),
                              "a", encoding="utf-8") as handle:
                        handle.write(json.dumps(
                            intent_row, ensure_ascii=False) + "\n")

    def _census_job(self, job) -> None:
        game_s, match_id = job
        try:
            census = admin(self.admin_dir, f"teams {int(time.time())}",
                           timeout_s=6)
        except Exception:
            census = ""
        if census and self.record_dir:
            with open(os.path.join(self.record_dir, "census.jsonl"),
                      "a", encoding="utf-8") as handle:
                handle.write(json.dumps(census_row(game_s, census),
                                        ensure_ascii=False) + "\n")
        won = bool(game_s > 30 and match_won(census))
        with self._cond:
            self._won_streak = self._won_streak + 1 if won else 0


def admin_reason(status: str) -> str | None:
    """The ``reason=...`` value of a refused admin request, else ``None``."""
    if "AI_TAKEOVER error" not in (status or ""):
        return None
    marker = "reason="
    return status.split(marker, 1)[1].strip() if marker in status else ""


def defeated(own_lost_at: float | None, now: float, grace_s: float) -> bool:
    """True when we had units and they have all been gone for ``grace_s``.

    A defeated player keeps receiving snapshots (the match goes on for the
    winner), so silence alone never ends the loop; this is the signal that the
    match is over for us.
    """
    return own_lost_at is not None and now - own_lost_at > grace_s


_TEAM_ROW = re.compile(
    r"team=(\d+), units=(\d+), buildings=(\d+), local=(true|false)")


def match_won(census_status: str) -> bool | None:
    """Read a ``teams`` census reply: True when only our team is left.

    ``None`` means the reply could not be parsed (keep playing).  The census
    is the agent's read-only whole-map count, so it also works under fog.
    """
    rows = _TEAM_ROW.findall(census_status or "")
    if not rows:
        return None
    if not any(local == "true" for _, _, _, local in rows):
        return None
    return not any(
        int(units) + int(buildings) > 0
        for team, units, buildings, local in rows
        # team -1 is the neutral side (map props/animals); it never counts.
        if local != "true" and int(team) >= 0
    )


def census_row(game_s: float, census: str) -> dict:
    """One ``census.jsonl`` line: the whole-map count at a game time.

    Keeping the census makes it possible to compare the real AI's growth
    (units/buildings over time) with the simulator's opponents.
    """
    return {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "game_s": float(game_s), "census": census}


def study_row(game_s: float, team: int, status: str) -> dict | None:
    """One ``ai-dump.jsonl`` line from a ``dump <team>`` admin reply.

    The agent sends the unit list as a single JSON string value so the
    one-line admin status stays parseable.  ``None`` means the reply was the
    "pending" placeholder and there is no data yet.
    """
    marker = " json="
    if not status or marker not in status:
        return None
    try:
        units = json.loads(status.split(marker, 1)[1])
    except (ValueError, TypeError):
        return None
    if not isinstance(units, list):
        return None
    funds = 0.0
    match = re.search(r"funds=([0-9.]+)", status)
    if match is not None:
        funds = float(match.group(1))
    return {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "game_s": float(game_s), "team": int(team), "funds": funds,
            "units": units}


def poll_study(admin_dir: Path, team: int, timeout_s: float = 6.0):
    """Ask for one whole-map team dump, retrying once past the pending line.

    The admin poller first writes ``AI_TAKEOVER command=pending request=...``
    before the game thread answers, so the first reply can be the placeholder;
    a second request sees the real answer to the first one.
    """
    for _ in range(2):
        try:
            status = admin(admin_dir, f"dump {team}", timeout_s=timeout_s)
        except Exception:
            return None
        row = study_row(0.0, team, status)
        if row is not None:
            return {"units": row["units"], "funds": row["funds"]}
    return None


def study_intent_row(game_s: float, team: int, status: str) -> dict | None:
    """One ``ai-intent.jsonl`` line from a ``dumpai <team>`` admin reply.

    The built-in AI's builder jobs name the building it is placing *before*
    the building exists, so these rows give dense build labels (the state
    diff in ``ai-dump`` only sees a building when it completes).
    """
    marker = " json="
    if not status or "command=dumpai " not in status or marker not in status:
        return None
    try:
        intent = json.loads(status.split(marker, 1)[1])
    except (ValueError, TypeError):
        return None
    if not isinstance(intent, list):
        return None
    return {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "game_s": float(game_s), "team": int(team), "intent": intent}


def poll_study_intent(admin_dir: Path, team: int, timeout_s: float = 6.0):
    """Ask for the built-in AI's task list, retrying past the pending line."""
    for _ in range(2):
        try:
            status = admin(admin_dir, f"dumpai {team}", timeout_s=timeout_s)
        except Exception:
            return None
        row = study_intent_row(0.0, team, status)
        if row is not None:
            return row["intent"]
    return None


def current_match_id(link, timeout_s: float = 5.0) -> str | None:
    """The id of whatever match is streaming right now (``None`` if idle).

    The loop must know this *before* requesting a new match: a match left over
    from an earlier run keeps streaming until the new one has loaded, and the
    id it holds is exactly the one ``wait_for_match`` has to reject.
    """
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        latest = link.observations.latest
        if latest is not None and latest.match_id:
            return latest.match_id
        time.sleep(0.1)
    return None


def wait_for_match(pilot: Pilot, timeout_s: float, avoid=()) -> str | None:
    """Wait until a match with our own units is streaming; return its id.

    ``avoid`` holds match ids that are already over (a previous match can keep
    streaming for a while after a new one is requested, and a loop that
    accepted it would send its takeover request to the old, still-active
    match).  ``None`` means no *new* match appeared in time.
    """
    avoid = {str(match) for match in avoid if match}
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            obs = pilot.observe(timeout_s=2.0)
        except Exception:
            time.sleep(0.5)
            continue
        if obs.match_id and obs.own and str(obs.match_id) not in avoid:
            return obs.match_id
        time.sleep(0.5)
    return None


def take_over(admin_dir: Path, difficulty: int, attempts: int = 5,
              wait_s: float = 2.0) -> bool:
    """Let the built-in AI play the local slot, retrying a busy takeover.

    ``ai_takeover_already_active`` is not fatal: it means the previous match's
    takeover has not been force-restored yet.  The game clears it while the new
    match loads, so a short retry loop is enough (observed: the refused request
    landed in the old match a second before the new one took over the engine).
    """
    for attempt in range(1, attempts + 1):
        status = admin(admin_dir, f"takeover {difficulty} {int(time.time() * 1000)}",
                       timeout_s=15)
        print(f"  takeover attempt {attempt}: {status}", flush=True)
        reason = admin_reason(status)
        if reason is None:
            return True
        if reason != "ai_takeover_already_active" or attempt == attempts:
            return False
        time.sleep(wait_s)
    return False


def _is_building(unit) -> bool:
    """``building`` from an observation object or a plain dict (default False)."""
    if isinstance(unit, dict):
        return bool(unit.get("building", False))
    return bool(getattr(unit, "building", False))


def cannot_rebuild(own_units) -> bool:
    """No building and no builder left: nothing can ever be produced again.

    The match normally ends when the last unit dies, but a lone combat unit
    can outlive the base: Lake match-22 left one helicopter stuck at (0,0)
    (out of bounds, so the enemy could never kill it) and the stream hung for
    30,000+ game seconds.  A side that cannot build cannot win, so the loop
    ends the match once this holds.
    """
    units = own_units or ()
    if not units:
        return False
    return building_count(units) == 0 and builder_count(units) == 0


def army_thin(own_units, army_at_most=0) -> bool:
    """True when the mobile army is at or below the threshold."""
    return sum(1 for unit in own_units if not _is_building(unit)) <= army_at_most


def building_count(own_units) -> int:
    """Own buildings in one observation (used by the economy-stall trigger)."""
    return sum(1 for unit in own_units or () if _is_building(unit))


def builder_count(own_units) -> int:
    """Own mobile construction units in one observation."""
    count = 0
    for unit in own_units or ():
        if _is_building(unit):
            continue
        domain = (unit.get("domain", "") if isinstance(unit, dict)
                  else getattr(unit, "domain", ""))
        if domain == "build":
            count += 1
    return count


def stall_detected(game_s, flat_since_s, stall_seconds, buildings, cap,
                   own_units) -> bool:
    """The economy stalled while there is still a builder to recover it.

    Windows with no builder left are worthless teacher data: the built-in AI
    just retried one extractor site at the dead base for the whole window
    (observed at 419 s and 569 s in dagger-stall1).
    """
    return bool(
        stall_seconds > 0 and flat_since_s is not None
        and game_s - flat_since_s >= stall_seconds
        and (cap <= 0 or (buildings or 0) <= cap)
        and builder_count(own_units) > 0)


def dagger_confirmed(game_s, thin_since, confirm_s) -> bool:
    """True once the army has stayed thin for ``confirm_s`` game seconds.

    A single empty snapshot (a snapshot gap, or the frame the last unit dies in)
    must not hand the slot to the teacher: observed at 221 s, the student still
    had 10 units when the takeover landed.
    """
    return thin_since is not None and game_s - thin_since >= confirm_s


def dagger_due(now_s, game_s, own_units, in_window, last_window_end_s,
               after_s, cooldown_s, seconds, army_at_most=0,
               stalled=False) -> bool:
    """True when the student's army is thin and the teacher may step in.

    ``seconds`` is the window length (not part of this test); it and ``now_s``
    are in the signature so the loop can pass its whole window state at once.
    ``army_at_most`` widens the trigger beyond "army wiped out": 2 also covers
    the states where the student is merely outnumbered.  ``stalled`` is the
    other trigger: the economy has stopped adding buildings while the student
    still has an army, which is where the real matches were lost.
    """
    if in_window or game_s < after_s:
        return False
    if last_window_end_s is not None and game_s - last_window_end_s < cooldown_s:
        return False
    return stalled or army_thin(own_units, army_at_most)


def dagger_row(event, game_s) -> dict:
    """One ``dagger.jsonl`` line marking a teacher window boundary."""
    return {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "event": event, "game_s": float(game_s)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=41236)
    ap.add_argument("--admin-dir", default="agent/logs-bot")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--scripted", choices=("swarm",), default=None,
                    help="use a hand-written macro policy instead of a checkpoint")
    ap.add_argument("--commander", choices=("llm",), default=None,
                    help="let the LLM commander decide (async directives)")
    ap.add_argument("--llm-model", default=None)
    ap.add_argument("--llm-refresh", type=float, default=6.0)
    ap.add_argument("--interval", type=float, default=0.0,
                    help="秒/决策；0 = 每帧推理一次（配合 --game-speed）")
    ap.add_argument("--game-speed", type=float,
                    default=float(os.environ.get("RW_GAME_SPEED", 100.0)),
                    help="初始游戏速度倍率（agent 的 l.bt，默认 100x；"
                         "auto-speed 会在此基础上跟随推理调整）")
    ap.add_argument("--no-auto-speed", dest="auto_speed", action="store_false",
                    default=os.environ.get("RW_AUTO_SPEED", "1")
                    not in ("0", "false", "no"),
                    help="固定 --game-speed，不让倍速跟随推理速度"
                         "（也可设 RW_AUTO_SPEED=0）")
    ap.add_argument("--speed-target", type=float,
                    default=float(os.environ.get("RW_SPEED_TARGET", 2.0)),
                    help="auto-speed 目标：一步决策推进多少游戏秒（默认 2）")
    ap.add_argument("--speed-min", type=float, default=1.0)
    ap.add_argument("--speed-max", type=float, default=200.0)
    ap.add_argument("--record-interval", type=float, default=10.0,
                    help="录制原始快照的最小游戏秒间隔（100x 下 1.0 会写爆磁盘，"
                         "10.0 ≈ 每真实秒 10 帧）")
    ap.add_argument("--matches", type=int, default=1,
                    help="number of missions to play before exiting")
    ap.add_argument("--mission-offset", type=int, default=0,
                    help="index into the built-in mission list to start from")
    ap.add_argument("--skirmish", default=None,
                    help='play a skirmish instead: "<aiCount> <difficulty> <map path>", '
                         'e.g. "5 3 maps/skirmish/[p6]Crossing (6p).tmx"; with '
                         '--map-pool the map path may be omitted, e.g. "1 3"')
    ap.add_argument("--map-pool", default=None, metavar="PATHS",
                    help="comma-separated map paths to rotate through, one per "
                         "match (requires --skirmish). It replaces any map "
                         "already in --skirmish from match 0 onwards, and each "
                         "label becomes '<ai> <difficulty> <map>'.")
    ap.add_argument("--teams", type=int, default=None, metavar="N",
                    help="aiTeams option for --skirmish (1 vs all, 2 = 1 ally vs all, "
                         "3 = 2 allies vs all, 4 = 3 allies vs all). Balanced teams "
                         'need aiCount = 2*(N-1)+1: --skirmish "3 3 <map>" --teams 2 '
                         "is a fair 2v2.")
    ap.add_argument("--record-dir", default="rl/runs/campaign-live")
    ap.add_argument("--log-dir", default="rl/runs/campaign-live-bot")
    ap.add_argument("--start-timeout", type=float, default=180.0)
    ap.add_argument("--stale-seconds", type=float, default=15.0,
                    help="no new snapshot for this long means the match ended")
    ap.add_argument("--defeat-seconds", type=float, default=20.0,
                    help="own units gone for this long means we lost the match")
    ap.add_argument("--max-match-seconds", type=float, default=0.0,
                    help="debug stop; 0 keeps the real match length")
    ap.add_argument("--explore", type=float, default=0.0,
                    help="fraction of build/train decisions that leave the most "
                         "likely action for the 2nd..k-th choice (opening variety)")
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=None,
                    help="seed for the decision sampler; None varies every run")
    ap.add_argument("--study-team", type=parse_teams, default=None,
                    help="also dump these teams' whole-map state to "
                         "ai-dump.jsonl (built-in AI study, read-only); "
                         "comma-separated, e.g. 0,1")
    ap.add_argument("--study-intent", action="store_true",
                    help="also record the built-in AI's own task list "
                         "(dumpai) to ai-intent.jsonl for dense build labels; "
                         "with --dagger this records the teacher's intents "
                         "inside the student-state windows only")
    ap.add_argument("--study-period", type=float, default=5.0)
    ap.add_argument("--takeover", type=int, default=None, metavar="DIFFICULTY",
                    help="let the game's built-in AI play the local slot at "
                         "this difficulty (0 medium .. 3 Impossible) for a "
                         "teacher-data run; the bot sends no commands at all")
    ap.add_argument("--dagger", type=int, default=None, metavar="DIFFICULTY",
                    help="enable DAgger: when the student's mobile army is gone, "
                         "let the built-in AI at this difficulty play the slot "
                         "briefly and record those student states as teacher data")
    ap.add_argument("--dagger-after", type=float, default=60.0,
                    help="do not trigger a DAgger window before this game time")
    ap.add_argument("--dagger-seconds", type=float, default=30.0,
                    help="how long the built-in AI keeps the slot per window")
    ap.add_argument("--dagger-cooldown", type=float, default=120.0,
                    help="minimum game seconds between two DAgger windows")
    ap.add_argument("--dagger-team", type=int, default=0,
                    help="local team id whose whole-map state is dumped in a window")
    ap.add_argument("--dagger-army-at-most", type=int, default=2,
                    help="trigger when our mobile unit count is at most this "
                         "(0 = only after the army is wiped out)")
    ap.add_argument("--dagger-confirm", type=float, default=5.0,
                    help="the army must stay thin this many game seconds before "
                         "the teacher steps in (one empty snapshot is not a rout)")
    ap.add_argument("--dagger-stall-seconds", type=float, default=0.0,
                    help="also let the teacher step in when the student has not "
                         "added a building for this many game seconds (0 = off); "
                         "captures the stalled mid-game economy the real matches "
                         "were lost to, while the army is still alive")
    ap.add_argument("--dagger-stall-buildings", type=int, default=0,
                    help="only use the stall trigger while the student owns at "
                         "most this many buildings (0 = no cap)")
    args = ap.parse_args(argv)

    if args.study_intent and args.study_team is None and args.dagger is None:
        print("error: --study-intent needs --study-team or --dagger",
              file=sys.stderr, flush=True)
        return 1
    if args.takeover is not None and args.dagger is not None:
        print("error: --dagger is a student-mode feature and cannot be "
              "combined with --takeover", file=sys.stderr, flush=True)
        return 1

    map_pool = None
    if args.map_pool is not None:
        if not args.skirmish:
            print("error: --map-pool needs --skirmish", file=sys.stderr,
                  flush=True)
            return 1
        try:
            map_pool = parse_map_pool(args.map_pool)
        except ValueError as exc:
            print(f"bad --map-pool: {exc}", file=sys.stderr, flush=True)
            return 1

    admin_dir = Path(args.admin_dir)
    if not admin_dir.is_dir():
        raise SystemExit(f"admin dir not found: {admin_dir}")

    record_path = None
    if args.record_dir:
        os.makedirs(args.record_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        record_path = os.path.join(args.record_dir, f"session-{stamp}.jsonl")

    link = GameLink(port=args.port, record_path=record_path,
                    record_min_game_s=args.record_interval)
    # 命令有效期按游戏内秒计；100x 下 10 游戏秒只有 0.1 真实秒，开局加载或
    # study 轮询一停顿命令就过期被丢（show58 第一个矿 t=7 下单、t=175 才被
    # agent 读到，直接废掉开局）。按倍速放大，保持约 4 真实秒的窗口。
    valid_for_s = max(20, int(10 * max(1.0, args.game_speed)))
    pilot = Pilot(link=link, valid_for_s=valid_for_s)
    pilot.start()
    commander = None
    if args.commander == "llm":
        from bridge.llm_commander import LlmCommander
        commander = LlmCommander(model=args.llm_model,
                                 refresh_s=args.llm_refresh)
        try:
            commander.start()
        except Exception as exc:
            print(f"cannot start the commander: {exc}", flush=True)
            link.stop()
            return 1
        print(f"commander: {commander.model} every {commander.refresh_s:.1f}s",
              flush=True)
    runner = None
    if args.takeover is None:
        runner = BotRunner(pilot, interval=args.interval, log_dir=args.log_dir,
                           checkpoint=args.checkpoint, scripted=args.scripted,
                           commander=commander, temperature=args.temperature,
                           explore=args.explore, top_k=args.top_k,
                           seed=args.seed, game_speed=args.game_speed or 1.0,
                           auto_speed=args.auto_speed,
                           speed_target_s=args.speed_target,
                           speed_min=args.speed_min,
                           speed_max=args.speed_max,
                           speed_setter=SpeedSetter(admin_dir)
                           if args.auto_speed else None)
        # 先把 torch/权重加载完再开局：首次 tick 才加载时，100x 下 1.5 真实秒
        # 会被游戏跑成 150+ 游戏秒，开局矿单直接过期（show58 每局都丢）。
        try:
            runner._get_policy()
        except Exception as exc:
            print(f"policy preload failed: {exc}", flush=True)
        print(f"bot decisions: {runner.log_path}", flush=True)
    else:
        print(f"teacher mode: built-in AI takes the local slot "
              f"(difficulty {args.takeover}); this bot sends no commands",
              flush=True)
    if record_path:
        print(f"recording: {record_path}", flush=True)

    poller = AdminPoller(admin_dir, args.record_dir)

    played = 0
    try:
        while played < args.matches:
            if args.skirmish:
                map_path = pick_map(map_pool, played) if map_pool else None
                label = skirmish_label(args.skirmish, args.teams, map_path)
                # skirmish_request appends the teams option itself, so hand it
                # the map-rotated value without the label's teams suffix.
                setup = (f"{_skirmish_prefix(args.skirmish)} {map_path}".strip()
                         if map_path else args.skirmish)
                try:
                    request = skirmish_request(setup, args.teams)
                except ValueError as exc:
                    print(f"bad skirmish setup: {exc}", flush=True)
                    return 1
            else:
                label = MISSIONS[(args.mission_offset + played) % len(MISSIONS)]
                request = f"startmission {label}"
            print(f"[{played + 1}/{args.matches}] starting {label}", flush=True)
            # A previous match keeps streaming until the new one has loaded,
            # so its id must not be accepted as "the match we started".
            old_match = current_match_id(link)
            stale = {old_match} if old_match else set()
            try:
                print(" ", admin(admin_dir, request), flush=True)
            except Exception as exc:
                print(f"  startmission failed: {exc}", flush=True)
                return 1
            match_id = wait_for_match(pilot, args.start_timeout, avoid=stale)
            if match_id is None:
                print("  match did not start; giving up", flush=True)
                return 1
            print(f"  match {match_id}", flush=True)
            poller.reset_won()
            # 加速游戏内时刻：直接改引擎的 l.bt（游戏自带的 Faster 键也只到
            # 64x，这个字段没有上限）。每局重新设置，防止新开局回到 1x。
            if args.game_speed and args.game_speed != 1.0:
                try:
                    print(" ", admin(admin_dir, f"speed {args.game_speed}",
                                     timeout_s=6), flush=True)
                except Exception as exc:
                    print(f"  speed change failed: {exc}", flush=True)
            if runner is not None:
                runner.speed_match_started()
            if args.takeover is not None:
                # The built-in AI plays our slot exactly like it plays the
                # enemy's: same start, same map, same difficulty.  This is
                # teacher data, not our policy's play - the runner never ticks.
                try:
                    taken = take_over(admin_dir, args.takeover)
                except Exception as exc:
                    print(f"  takeover failed: {exc}", flush=True)
                    return 1
                if not taken:
                    print("  takeover refused; giving up", flush=True)
                    return 1

            last_seq = None
            last_change = time.time()
            started = time.time()
            stall_kept = 0
            last_link_error = None
            last_obs = None
            had_own = False
            own_lost_at = None
            outcome = "ended"
            next_census = time.time() + CENSUS_PERIOD_S
            next_study = time.time() + args.study_period
            # 每轮只 dump 一个队伍（轮流）；dump/census 都放到后台线程，
            # 主循环不再因 admin 请求阻塞（见 AdminPoller）。
            study_turn = 0
            dagger_started = None
            dagger_last_end = None
            thin_since = None
            next_dagger_study = 0.0
            buildings_now = None
            buildings_flat_since = None
            while True:
                # 链路层错误（超长行、坏 JSON）以前完全不可见，排查时只能靠猜。
                if link.errors and link.errors[-1] != last_link_error:
                    last_link_error = link.errors[-1]
                    print(f"  link error: {last_link_error}", flush=True)
                latest = link.observations.latest
                if latest is not None and latest.seq != last_seq:
                    last_seq = latest.seq
                    last_change = time.time()
                    last_obs = latest
                    if latest.own:
                        had_own = True
                        own_lost_at = None
                    elif had_own and own_lost_at is None:
                        own_lost_at = time.time()
                    # 只剩不能造东西的残兵（无建筑无建造者）时，对局已经输了，
                    # 但最后一个单位可能卡在越界格（Lake match-22 的 (0,0)
                    # 直升机）永远不死，把整条流水线拖死。确认残兵无建造能力后
                    # 计入同一段宽限期，超时即判负。
                    if cannot_rebuild(latest.own) and own_lost_at is None:
                        own_lost_at = time.time()
                    count = building_count(latest.own)
                    if buildings_now is None or count != buildings_now:
                        buildings_now = count
                        buildings_flat_since = latest.game_s
                if dagger_started is not None:
                    # The teacher owns the slot: the runner must not send
                    # commands, it would fight the built-in AI for them.
                    if (latest is not None
                            and latest.game_s - dagger_started >= args.dagger_seconds):
                        try:
                            print(" ", admin(admin_dir, "release", timeout_s=6),
                                  flush=True)
                        except Exception as exc:
                            print(f"  release failed: {exc}", flush=True)
                        dagger_last_end = latest.game_s
                        dagger_started = None
                        own_lost_at = None
                        if args.record_dir:
                            with open(os.path.join(args.record_dir, "dagger.jsonl"),
                                      "a", encoding="utf-8") as handle:
                                handle.write(json.dumps(
                                    dagger_row("end", latest.game_s),
                                    ensure_ascii=False) + "\n")
                        print(f"  dagger: teacher released at "
                              f"{latest.game_s:.0f} s", flush=True)
                    elif latest is not None and time.time() >= next_dagger_study:
                        # Same row shape as the teacher-mode study dump: the
                        # teacher's play in the state the student produced.
                        next_dagger_study = time.time() + args.study_period
                        poller.submit_study(args.dagger_team, latest.game_s,
                                            latest.match_id, args.study_intent)
                else:
                    if runner is not None:
                        try:
                            runner.tick()
                        except Exception as exc:
                            print(f"  tick error: {exc}", flush=True)
                    stalled = bool(
                        latest is not None
                        and stall_detected(
                            latest.game_s, buildings_flat_since,
                            args.dagger_stall_seconds, buildings_now,
                            args.dagger_stall_buildings, latest.own))
                    if args.dagger is not None and latest is not None:
                        if (army_thin(latest.own, args.dagger_army_at_most)
                                or stalled):
                            if thin_since is None:
                                thin_since = latest.game_s
                        else:
                            thin_since = None
                    if (args.dagger is not None and latest is not None
                            and dagger_due(
                                time.time(), latest.game_s, latest.own, False,
                                dagger_last_end, args.dagger_after,
                                args.dagger_cooldown, args.dagger_seconds,
                                args.dagger_army_at_most, stalled=stalled)
                            and dagger_confirmed(latest.game_s, thin_since,
                                                 args.dagger_confirm)):
                        try:
                            taken = take_over(admin_dir, args.dagger)
                        except Exception as exc:
                            print(f"  dagger takeover failed: {exc}", flush=True)
                            taken = False
                        if taken:
                            dagger_started = latest.game_s
                            next_dagger_study = time.time()
                            own_lost_at = None
                            if args.record_dir:
                                with open(os.path.join(args.record_dir,
                                                       "dagger.jsonl"),
                                          "a", encoding="utf-8") as handle:
                                    handle.write(json.dumps(
                                        dagger_row("start", latest.game_s),
                                        ensure_ascii=False) + "\n")
                            print(f"  dagger: teacher takes the slot at "
                                  f"{latest.game_s:.0f} s", flush=True)
                        else:
                            # A refused takeover waits out the cooldown instead
                            # of hammering the admin channel every tick.
                            print("  dagger: takeover refused; waiting out "
                                  "the cooldown", flush=True)
                            dagger_last_end = latest.game_s
                if (args.study_team is not None and latest is not None
                        and time.time() >= next_study):
                    # Whole-map dump (ignores fog): the built-in AI's building
                    # layout, production queues and unit orders, recorded every
                    # few seconds.  In teacher mode both teams are dumped, so
                    # the teacher's play from *our* starting slot is captured
                    # together with the opponent's.  Runs on the poller thread.
                    next_study = time.time() + args.study_period
                    teams = list(args.study_team)
                    team = teams[study_turn % len(teams)]
                    study_turn += 1
                    poller.submit_study(team, latest.game_s, latest.match_id,
                                        args.study_intent)
                if time.time() >= next_census and latest is not None:
                    # Whole-map census (ignores fog): the only reliable "all
                    # enemies are gone" signal, which no snapshot can give.
                    # Runs on the poller thread; the win streak below is what
                    # the loop reacts to.
                    next_census = time.time() + CENSUS_PERIOD_S
                    poller.submit_census(latest.game_s, latest.match_id)
                if poller.won_streak() >= 2:
                    outcome = "won"
                    print("  all enemy teams are gone: victory", flush=True)
                    break
                # 决策本身可能一次跑几十秒；这期间快照一直在 reader 线程里更新，
                # 主循环却看不到。先吸收这些快照再判“静默”，否则会把一次卡顿
                # 当成比赛结束（show64 有 6 局这样被误杀）。
                latest = link.observations.latest
                if latest is not None and latest.seq != last_seq:
                    last_seq = latest.seq
                    last_change = time.time()
                    last_obs = latest
                # An active DAgger window is the teacher rebuilding, not a loss.
                lost = (dagger_started is None
                        and defeated(own_lost_at, time.time(),
                                     args.defeat_seconds))
                silent = time.time() - last_change > args.stale_seconds
                if lost or silent:
                    # A paused dialog (an autosave error, a briefing, a result
                    # screen) stops the clock without ending the match.  Only
                    # treat silence as the end when nothing is waiting to be
                    # dismissed.
                    try:
                        status = admin(admin_dir, "ui", timeout_s=6)
                    except Exception:
                        status = ""
                    if "popup_present=true" in status:
                        print("  paused by a popup; dismissing", flush=True)
                        try:
                            admin(admin_dir, "dismiss", timeout_s=6)
                        except Exception as exc:
                            print(f"  dismiss failed: {exc}", flush=True)
                        last_change = time.time()
                        if silent and not lost:
                            continue
                    if silent and not lost and stall_kept < 20:
                        # 快照停住也可能只是主循环被慢决策卡住；admin 的 teams
                        # 还能看到本队就说明对局没结束，继续打。
                        try:
                            teams = admin(admin_dir,
                                          f"teams {int(time.time())}",
                                          timeout_s=6)
                        except Exception:
                            teams = ""
                        if "local=true" in (teams or ""):
                            stall_kept += 1
                            print("  snapshots stalled but the match is still "
                                  "running; keeping it", flush=True)
                            last_change = time.time()
                            continue
                    if lost:
                        outcome = "defeated"
                        print("  own side eliminated (no units or buildings): "
                              "defeat", flush=True)
                    else:
                        print("  match ended (no snapshots)", flush=True)
                    break
                if args.max_match_seconds and time.time() - started > args.max_match_seconds:
                    print("  stopping match early (debug flag)", flush=True)
                    break
                # interval 0 = 每帧推理：tick 自己会等下一帧快照，这里几乎
                # 不睡，把决策频率交给帧率而不是 50ms 的轮询。
                time.sleep(0.001 if args.interval <= 0
                           else max(0.05, args.interval * 0.5))

            played += 1
            if last_obs is not None:
                summary = {
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "label": label,
                    "match_id": last_obs.match_id,
                    "game_s": last_obs.game_s,
                    "own_units": len(last_obs.own),
                    "own_buildings": sum(1 for u in last_obs.own if u.building),
                    "funds": last_obs.funds,
                    "visible_enemies": len(last_obs.enemies),
                    "result": outcome,
                }
                print(f"  result {json.dumps(summary, ensure_ascii=False)}", flush=True)
                if args.record_dir:
                    with open(os.path.join(args.record_dir, "results.jsonl"), "a",
                              encoding="utf-8") as handle:
                        handle.write(json.dumps(summary, ensure_ascii=False) + "\n")
            for request in ("dismiss", "menu"):
                try:
                    print(" ", admin(admin_dir, request), flush=True)
                except Exception as exc:
                    print(f"  {request} failed: {exc}", flush=True)
            time.sleep(2.0)
    except KeyboardInterrupt:
        print("interrupted", flush=True)
    finally:
        if commander is not None:
            commander.stop()
        if runner is not None:
            runner.close()
        link.stop()
    print(f"played {played} match(es); recording at {record_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
