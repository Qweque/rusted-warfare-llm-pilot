"""Claude Code slow-layer seat.

Each slow role owns one long-lived Claude Code conversation.  A prompt starts
one short-lived ``claude -p`` process that continues this role's own session,
so no model work happens while a seat is idle and no process stays resident
between turns.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from bridge.rts.seats.acp import SeatReply
from bridge.rts.seats.config import SeatConfig


class ClaudeSeatError(RuntimeError):
    pass


class ClaudeSeatTimeoutError(ClaudeSeatError, TimeoutError):
    pass


class ClaudeSeatConfigurationError(ClaudeSeatError):
    pass


class ClaudeSeatResponseError(ClaudeSeatError):
    pass


class ClaudeCLISeat:
    def __init__(
        self,
        config: SeatConfig,
        cwd: str | os.PathLike[str],
        executable: str | os.PathLike[str] | None = None,
        env: Mapping[str, str] | None = None,
        popen_factory: Callable[..., Any] = subprocess.Popen,
    ) -> None:
        self.config = config
        self.cwd = Path(cwd).resolve()
        self.executable = str(executable) if executable else ""
        self._explicit_executable = bool(executable)
        self._env = dict(env) if env is not None else None
        self._popen_factory = popen_factory
        self._session_id: str | None = None
        self._session_exists = False
        self._started = False
        self._process: Any = None
        self._process_lock = threading.Lock()

    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def started(self) -> bool:
        return self._started

    def start(self, session_id: str | None = None, timeout_s: float | None = None) -> str:
        if self._started:
            if session_id is not None and session_id != self._session_id:
                raise ClaudeSeatError("a seat cannot switch to another role session")
            return self._session_id or ""
        self._require_executable()
        if session_id is None:
            session_id = str(uuid.uuid4())
            session_exists = False
        else:
            self._validate_session_id(session_id)
            session_exists = True
        self._session_id = session_id
        self._session_exists = session_exists
        self._started = True
        return session_id

    def resume(self, timeout_s: float | None = None) -> str:
        self._require_executable()
        if not self._session_id:
            raise ClaudeSeatError("no explicit session id is available")
        self._validate_session_id(self._session_id)
        self._session_exists = True
        self._started = True
        return self._session_id

    def prompt(self, text: str, timeout_s: float | None = None) -> SeatReply:
        if not self._started or not self._session_id:
            raise ClaudeSeatError("seat has not been started")
        if not text:
            raise ValueError("prompt text is required")
        if timeout_s is not None and timeout_s <= 0:
            raise ValueError("timeout must be positive")
        session_id = self._session_id
        process = self._spawn()
        try:
            self._write_prompt(process, text)
            events = self._collect(process, timeout_s)
        finally:
            with self._process_lock:
                self._process = None
        outcome = _read_outcome(events)
        returned = outcome["session_id"] or session_id
        if returned != session_id:
            raise ClaudeSeatResponseError(
                f"Claude Code answered with a different session id: {returned}"
            )
        self._session_exists = True
        return SeatReply(session_id, outcome["text"], outcome["stop_reason"])

    def cancel(self) -> bool:
        with self._process_lock:
            process = self._process
        if process is None or process.poll() is not None:
            return False
        try:
            process.terminate()
        except OSError:
            return False
        return True

    def close(self, timeout_s: float | None = None) -> None:
        self.cancel()
        self._started = False
        self._session_exists = False

    def command(self) -> tuple[str, ...]:
        self._require_executable()
        if not self._session_id:
            raise ClaudeSeatError("seat has no session")
        args = [
            self.executable,
            "-p",
            "--output-format", "stream-json",
            "--verbose",
            "--model", self.config.model_id,
            "--effort", self.config.thinking,
            "--permission-mode", self.config.mode,
        ]
        if self._session_exists:
            args.extend(["--resume", self._session_id])
        else:
            args.extend(["--session-id", self._session_id])
        return tuple(args)

    def _spawn(self) -> Any:
        env = dict(os.environ if self._env is None else self._env)
        try:
            process = self._popen_factory(
                list(self.command()),
                cwd=str(self.cwd),
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            raise ClaudeSeatError(f"could not start Claude Code: {exc}") from None
        with self._process_lock:
            self._process = process
        return process

    @staticmethod
    def _write_prompt(process: Any, text: str) -> None:
        try:
            process.stdin.write(text)
            process.stdin.close()
        except (OSError, ValueError) as exc:
            raise ClaudeSeatError(f"could not send prompt to Claude Code: {exc}") from None

    def _collect(self, process: Any, timeout_s: float | None) -> list[dict[str, Any]]:
        lines: queue.Queue[Any] = queue.Queue()
        errors: list[str] = []

        def pump_stdout() -> None:
            try:
                for line in process.stdout:
                    lines.put(line)
            finally:
                lines.put(None)

        def pump_stderr() -> None:
            try:
                for line in process.stderr:
                    if len(errors) < 40:
                        errors.append(line.rstrip())
            except (OSError, ValueError):
                pass

        stdout_thread = threading.Thread(target=pump_stdout, name="rts-claude-stdout", daemon=True)
        stderr_thread = threading.Thread(target=pump_stderr, name="rts-claude-stderr", daemon=True)
        stdout_thread.start()
        stderr_thread.start()

        events: list[dict[str, Any]] = []
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        while True:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                self._stop(process)
                raise ClaudeSeatTimeoutError("Claude Code prompt timed out")
            try:
                line = lines.get(timeout=remaining)
            except queue.Empty:
                self._stop(process)
                raise ClaudeSeatTimeoutError("Claude Code prompt timed out") from None
            if line is None:
                break
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                events.append(event)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._stop(process)
            raise ClaudeSeatError("Claude Code did not exit after its result") from None
        stderr_thread.join(timeout=1)
        if process.returncode not in (0, None) and not _has_result(events):
            detail = " | ".join(errors[-5:]) or f"exit code {process.returncode}"
            raise ClaudeSeatResponseError(f"Claude Code failed: {detail[:500]}")
        if not _has_result(events):
            detail = " | ".join(errors[-5:]) or "no result event"
            raise ClaudeSeatResponseError(f"Claude Code returned no result: {detail[:500]}")
        return events

    @staticmethod
    def _stop(process: Any) -> None:
        try:
            process.terminate()
        except OSError:
            return
        try:
            process.wait(timeout=5)
        except (subprocess.TimeoutExpired, OSError):
            try:
                process.kill()
            except OSError:
                pass

    def _require_executable(self) -> None:
        if self._explicit_executable:
            if not Path(self.executable).is_file():
                raise ClaudeSeatConfigurationError(
                    f"claude executable not found at {self.executable}"
                )
            return
        found = shutil.which("claude")
        if not found:
            raise ClaudeSeatConfigurationError("claude executable not found; install Claude Code first")
        self.executable = found

    @staticmethod
    def _validate_session_id(session_id: str) -> None:
        try:
            parsed = uuid.UUID(session_id)
        except (ValueError, AttributeError, TypeError):
            raise ValueError("Claude Code session ids must be UUIDs") from None
        if str(parsed) != session_id.lower():
            raise ValueError("Claude Code session ids must be canonical UUIDs")


def _has_result(events: Sequence[dict[str, Any]]) -> bool:
    return any(event.get("type") == "result" for event in events)


def _read_outcome(events: Sequence[dict[str, Any]]) -> dict[str, Any]:
    chunks: list[str] = []
    session_id = ""
    result: dict[str, Any] | None = None
    for event in events:
        kind = event.get("type")
        if isinstance(event.get("session_id"), str) and event["session_id"]:
            session_id = event["session_id"]
        if kind == "assistant":
            message = event.get("message") or {}
            content = message.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                        chunks.append(block["text"])
        elif kind == "result":
            result = event
    if result is None:
        raise ClaudeSeatResponseError("Claude Code returned no result event")
    subtype = result.get("subtype")
    stop_reason = "end_turn" if subtype == "success" else str(subtype or "unknown")
    if result.get("is_error"):
        message = result.get("result")
        detail = message if isinstance(message, str) and message else stop_reason
        raise ClaudeSeatResponseError(f"Claude Code reported an error: {detail[:500]}")
    text = result.get("result")
    if not isinstance(text, str) or not text:
        text = "".join(chunks)
    return {"text": text, "stop_reason": stop_reason, "session_id": session_id}
