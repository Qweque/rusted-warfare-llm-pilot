"""Typed input actions with the bookkeeping AGENTS.md requires.

Every action carries a request id, task, the state it was based on, an expiry
and the real send result; the executor writes one JSONL line per action so a
match can be replayed and audited.  Only one process may drive the input at a
time (one writer per match).
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from . import virtual, win32

DEFAULT_LOG = Path(__file__).resolve().parent.parent / "agent" / "logs" / "input-log.jsonl"
LOCK_PATH = Path(__file__).resolve().parent.parent / "agent" / "logs" / ".input-writer.lock"

VK = {
    "esc": 0x1B, "enter": 0x0D, "space": 0x20, "tab": 0x09, "backspace": 0x08,
    "shift": 0x10, "ctrl": 0x11, "alt": 0x12,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
    "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
    "delete": 0x2E, "insert": 0x2D,
    "0": 0x30, "1": 0x31, "2": 0x32, "3": 0x33, "4": 0x34,
    "5": 0x35, "6": 0x36, "7": 0x37, "8": 0x38, "9": 0x39,
}
for _letter in "abcdefghijklmnopqrstuvwxyz":
    VK[_letter] = ord(_letter.upper())
for _f in range(1, 13):
    VK[f"f{_f}"] = 0x6F + _f


def vk_of(name: str) -> int:
    key = name.lower()
    if key not in VK:
        raise ValueError(f"unknown key {name!r}")
    return VK[key]


@dataclass
class Action:
    kind: str                       # click | move | drag | key | hotkey | wheel
    params: dict
    request_id: str = field(default_factory=lambda: "act-" + uuid.uuid4().hex[:10])
    task_id: str = "input"
    backend: str = "virtual"        # virtual (PostMessage) | real (SendInput)
    basis: str = ""
    created_at: float = field(default_factory=time.time)
    valid_until: float = field(default_factory=lambda: time.time() + 5.0)
    success: bool | None = None
    error: str | None = None
    latency_ms: float | None = None

    def expired(self) -> bool:
        return time.time() > self.valid_until

    def as_dict(self) -> dict:
        return {
            "kind": self.kind, "params": self.params,
            "request_id": self.request_id, "task_id": self.task_id,
            "backend": self.backend,
            "basis": self.basis, "created_at": round(self.created_at, 3),
            "valid_until": round(self.valid_until, 3),
            "success": self.success, "error": self.error,
            "latency_ms": None if self.latency_ms is None else round(self.latency_ms, 3),
        }


class WriterLocked(RuntimeError):
    pass


class InputExecutor:
    """Sends actions to the game window and records exactly what happened."""

    def __init__(self, window: win32.GameWindow | None = None,
                 log_path: Path = DEFAULT_LOG, backend: str = "virtual",
                 autoraise: bool = False):
        self.window = window or win32.GameWindow.locate()
        self.log_path = Path(log_path)
        self.backend = backend
        self.autoraise = autoraise
        self._lock_handle = None
        self._acquire_writer_lock()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------- locking
    def _acquire_writer_lock(self) -> None:
        LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        if LOCK_PATH.exists():
            try:
                other = int(LOCK_PATH.read_text().strip() or "0")
            except ValueError:
                other = 0
            if other and other != os.getpid():
                raise WriterLocked(f"another input writer holds the lock: pid {other}")
        LOCK_PATH.write_text(str(os.getpid()))

    def close(self) -> None:
        try:
            if LOCK_PATH.exists() and LOCK_PATH.read_text().strip() == str(os.getpid()):
                LOCK_PATH.unlink()
        except OSError:
            pass

    def __enter__(self) -> "InputExecutor":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------- dispatch
    def _ensure_foreground(self) -> None:
        if not self.window.is_foreground():
            if not self.autoraise:
                raise RuntimeError("game window is not in the foreground")
            self.window.raise_to_front()
            deadline = time.time() + 1.0
            while time.time() < deadline and not self.window.is_foreground():
                time.sleep(0.01)
            if not self.window.is_foreground():
                raise RuntimeError("could not bring the game window to the front")

    def _screen_point(self, point) -> tuple[int, int]:
        x, y = point
        return self.window.to_screen(float(x), float(y))

    def execute(self, action: Action) -> Action:
        start = time.perf_counter()
        try:
            if action.expired():
                raise RuntimeError("action expired before dispatch")
            action.backend = self.backend
            if self.backend == "virtual":
                self._dispatch_virtual(action)
            elif self.backend == "real":
                self._ensure_foreground()
                self._dispatch_real(action)
            else:
                raise ValueError(f"unknown backend {self.backend!r}")
            action.success = True
            action.error = None
        except Exception as failure:
            action.success = False
            action.error = str(failure)
        finally:
            action.latency_ms = (time.perf_counter() - start) * 1000.0
            self._log(action)
        return action

    # -- virtual backend: window messages, the user keeps the real mouse/keyboard
    def _dispatch_virtual(self, action: Action) -> None:
        hwnd = self.window.hwnd
        kind, p = action.kind, action.params
        if kind == "move":
            x, y = self._client_point(p["to"])
            virtual.move(hwnd, x, y)
        elif kind == "click":
            x, y = self._client_point(p["at"])
            virtual.click(hwnd, x, y, p.get("button", "left"))
        elif kind == "drag":
            x0, y0 = self._client_point(p["start"])
            x1, y1 = self._client_point(p["end"])
            virtual.drag(hwnd, x0, y0, x1, y1, p.get("button", "left"),
                         int(p.get("steps", 12)))
        elif kind == "key":
            virtual.key_tap(hwnd, vk_of(p["key"]))
        elif kind == "hotkey":
            keys = [vk_of(k) for k in p["keys"]]
            for key in keys:
                virtual.key_down(hwnd, key)
            for key in reversed(keys):
                virtual.key_up(hwnd, key)
        elif kind == "wheel":
            x, y = self._client_point(p["at"])
            virtual.wheel(hwnd, x, y, int(p["delta"]))
        else:
            raise ValueError(f"unsupported action kind {kind!r}")

    # -- real backend: SendInput (only after training is done and on request)
    def _dispatch_real(self, action: Action) -> None:
        kind, p = action.kind, action.params
        if kind == "move":
            win32.mouse_move(*self._screen_point(p["to"]))
        elif kind == "click":
            win32.mouse_move(*self._screen_point(p["at"]))
            button = p.get("button", "left")
            win32.mouse_down(button)
            win32.mouse_up(button)
        elif kind == "drag":
            x0, y0 = self._screen_point(p["start"])
            x1, y1 = self._screen_point(p["end"])
            win32.mouse_move(x0, y0)
            win32.mouse_down(p.get("button", "left"))
            steps = max(1, int(p.get("steps", 12)))
            for i in range(1, steps + 1):
                win32.mouse_move(x0 + (x1 - x0) * i // steps,
                                 y0 + (y1 - y0) * i // steps)
                time.sleep(0.008)
            win32.mouse_up(p.get("button", "left"))
        elif kind == "key":
            win32.key_tap(vk_of(p["key"]))
        elif kind == "hotkey":
            keys = [vk_of(k) for k in p["keys"]]
            for key in keys:
                win32.key_down(key)
            for key in reversed(keys):
                win32.key_up(key)
        elif kind == "wheel":
            win32.wheel(int(p["delta"]))
        else:
            raise ValueError(f"unsupported action kind {kind!r}")

    def _client_point(self, point) -> tuple[int, int]:
        x, y = int(round(point[0])), int(round(point[1]))
        _, _, width, height = self.window.client_rect()
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"client point ({x},{y}) outside {width}x{height}")
        return x, y

    def _log(self, action: Action) -> None:
        with open(self.log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(action.as_dict(), ensure_ascii=False) + "\n")


# ----------------------------------------------------------- RTS primitives
def click(at, button: str = "left", **kwargs) -> Action:
    return Action("click", {"at": tuple(at), "button": button}, **kwargs)


def drag_box(start, end, **kwargs) -> Action:
    return Action("drag", {"start": tuple(start), "end": tuple(end)}, **kwargs)


def move_to(at, **kwargs) -> Action:
    return Action("move", {"to": tuple(at)}, **kwargs)


def press(key: str, **kwargs) -> Action:
    return Action("key", {"key": key}, **kwargs)


def hotkey(*keys: str, **kwargs) -> Action:
    return Action("hotkey", {"keys": list(keys)}, **kwargs)
