"""Async LLM commander for the real game.

The model never blocks the 0.5 s game tick: a background thread refreshes a
:class:`~bridge.llm_directive.Directive` every few seconds (or when the game
state changes enough), and the game loop executes the latest directive.
While a slow call is in flight the executor keeps using the previous, valid
directive, so latency shows up as "how often the plan is revised", not as a
stall in play.

Credentials come from the environment only (``ANTHROPIC_AUTH_TOKEN`` or
``ANTHROPIC_API_KEY``); they are never logged, printed or written to a file.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Mapping

from .llm_directive import Directive, parse_directive

DEFAULT_MODEL = "claude-haiku-5-5"
DEFAULT_REFRESH_S = 6.0
DEFAULT_TIMEOUT_S = 25.0
MIN_REFRESH_S = 1.0

SYSTEM_PROMPT = """You are the commander of one side in a real-time strategy game
(Rusted Warfare). A deterministic executor runs your orders every 0.5 seconds.
You do not click units; you write a directive with targets, a build priority,
an army mix and a posture. It stays valid until valid_until_game_s.

Reply with ONE JSON object and nothing else:
{
  "econ_priority": ["extractor","factory","turret","upgrade_extractor","air_factory"],
  "targets": {"extractor": <int>, "factory": <int>, "turret": <int>, "air_factory": <int>},
  "upgrade_extractor": <bool>,
  "tank_share": <0..1>, "artillery_share": <0..1>,
  "aa_hulls": <int>,
  "posture": "produce" | "defend" | "attack",
  "valid_until_game_s": <game second, usually now+10..25>,
  "reason": "<short reason>"
}

Rules that keep you alive:
- The state includes resources_total and free_extractor_sites. Never ask for
  more extractors than (current extractors + free_extractor_sites): an
  impossible target would pin production forever. Some pools are behind water
  or enemy lines and are not in free_extractor_sites.
- Build order in econ_priority is executed literally; put the most urgent
  target first. Unmet targets are built; no target is ever forgotten.
- Production follows the requested hull mix; posture controls movement.
- If enemy air is visible, ask for aa_hulls >= 2; ground tanks cannot shoot air.
- If your army is much smaller than the visible enemy army, use "defend".
- Never set every target to zero; a stalled economy loses the game.
"""


def _state_summary(obs, map_data: Mapping[str, Any] | None,
                   extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Compact, token-cheap state for the prompt."""
    from .llm_directive import COUNT_KEY  # local import keeps this module light

    counts = {"extractor": 0, "extractor2": 0, "factory": 0, "turret": 0,
              "airfactory": 0, "tank": 0, "artillery": 0, "air": 0,
              "builder": 0}
    try:
        from rl.real_bc import classify_building, classify_unit
        for unit in obs.own:
            if getattr(unit, "building", False):
                kind = classify_building(getattr(unit, "type", ""))
                if kind is None:
                    continue
                base, tier = kind
                key = base if base != "extractor" else (
                    "extractor" if tier == 1 else "extractor2")
                counts[key] = counts.get(key, 0) + 1
            else:
                kind = classify_unit(getattr(unit, "type", ""))
                if kind:
                    counts[kind] = counts.get(kind, 0) + 1
    except Exception:
        pass
    enemies = getattr(obs, "enemies", ()) or ()
    enemy_mobile = 0
    enemy_air = 0
    for unit in enemies:
        if getattr(unit, "building", False):
            continue
        enemy_mobile += 1
        if getattr(unit, "domain", "") == "air":
            enemy_air += 1
    summary = {
        "game_s": round(float(obs.game_s), 1),
        "funds": round(float(obs.funds), 0),
        "own": counts,
        "enemy_visible_mobile": enemy_mobile,
        "enemy_visible_air": enemy_air,
        "map": {"width": (map_data or {}).get("width"),
                "height": (map_data or {}).get("height")},
    }
    if extra:
        summary.update(extra)
    return summary


def extract_text(reply: Mapping[str, Any]) -> str:
    """First text block of an Anthropic Messages API reply."""
    content = reply.get("content") if isinstance(reply, Mapping) else None
    if isinstance(content, list):
        for block in content:
            if isinstance(block, Mapping) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    return text
    if isinstance(reply, Mapping) and isinstance(reply.get("text"), str):
        return reply["text"]
    raise ValueError("reply has no text block")


def parse_json_reply(text: str) -> dict[str, Any]:
    """Tolerate code fences and stray prose around the JSON object."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in reply")
    data = json.loads(cleaned[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("reply JSON is not an object")
    return data


class LlmCommander:
    """Background directive refresher.  ``observe()`` is cheap and thread-safe."""

    def __init__(self, model: str | None = None,
                 refresh_s: float = DEFAULT_REFRESH_S,
                 timeout_s: float = DEFAULT_TIMEOUT_S,
                 base_url: str | None = None,
                 token: str | None = None,
                 log: Callable[[str], None] = print):
        self.model = model or os.environ.get("ANTHROPIC_DEFAULT_HAIKU_MODEL") \
            or DEFAULT_MODEL
        self.refresh_s = max(MIN_REFRESH_S, float(refresh_s))
        self.timeout_s = float(timeout_s)
        self.base_url = (base_url or os.environ.get("ANTHROPIC_BASE_URL")
                         or "https://api.anthropic.com").rstrip("/")
        self._token = token or os.environ.get("ANTHROPIC_AUTH_TOKEN") \
            or os.environ.get("ANTHROPIC_API_KEY")
        self._log = log
        self._lock = threading.Lock()
        self._state: dict[str, Any] | None = None
        self._directive: Directive | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_latency_s: float | None = None
        self.last_error: str | None = None
        self.calls = 0

    # ----------------------------------------------------------- observation
    def observe(self, obs, map_data=None, extra=None) -> None:
        summary = _state_summary(obs, map_data, extra)
        with self._lock:
            self._state = summary

    def directive(self) -> Directive | None:
        with self._lock:
            return self._directive

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if not self._token:
            raise RuntimeError(
                "no LLM credential: set ANTHROPIC_AUTH_TOKEN or ANTHROPIC_API_KEY")
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="llm-commander",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    # ------------------------------------------------------------------ loop
    def _loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                state = dict(self._state) if self._state else None
            if state is not None:
                game_s = float(state.get("game_s", 0.0))
                try:
                    directive = self._ask(state)
                except Exception as exc:  # network, HTTP, JSON, validation
                    self.last_error = f"{type(exc).__name__}: {exc}"
                    self._log(f"llm commander: {self.last_error}")
                else:
                    self.last_error = None
                    with self._lock:
                        self._directive = directive
                    self._log(
                        f"llm directive until {directive.valid_until_game_s:.0f}s "
                        f"({directive.expired(game_s) and 'expired' or 'fresh'}): "
                        f"{directive.reason}")
            self._stop.wait(self.refresh_s)

    def _ask(self, state: Mapping[str, Any]) -> Directive:
        now = float(state.get("game_s", 0.0))
        payload = {
            "model": self.model,
            # 400 truncated some JSON replies mid-object (measured: three
            # "Expecting ',' delimiter" errors in one match).
            "max_tokens": 800,
            "temperature": 0.2,
            "system": SYSTEM_PROMPT,
            "messages": [{
                "role": "user",
                "content": "Current state (JSON):\n" + json.dumps(state, ensure_ascii=False)
                           + f"\nWrite the next directive. now={now:.0f}.",
            }],
        }
        request = urllib.request.Request(
            f"{self.base_url}/v1/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST")
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            body = json.loads(response.read().decode("utf-8"))
        self.last_latency_s = time.perf_counter() - started
        self.calls += 1
        return parse_directive(parse_json_reply(extract_text(body)), now_s=now)

    def _headers(self) -> dict[str, str]:
        headers = {
            "content-type": "application/json",
            "anthropic-version": "2023-06-01",
        }
        # The Claude Code style token is sent as a bearer; a plain API key
        # goes in x-api-key.  Neither is ever logged.
        if os.environ.get("ANTHROPIC_AUTH_TOKEN") and self._token == \
                os.environ.get("ANTHROPIC_AUTH_TOKEN"):
            headers["authorization"] = f"Bearer {self._token}"
        else:
            headers["x-api-key"] = str(self._token)
        return headers
