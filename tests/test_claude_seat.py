import json
import os
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bridge.rts.contracts import Role
from bridge.rts.seats import SEAT_CONFIGS
from bridge.rts.seats.claude import (
    ClaudeCLISeat,
    ClaudeSeatConfigurationError,
    ClaudeSeatError,
    ClaudeSeatResponseError,
    ClaudeSeatTimeoutError,
)


class FakeStdin:
    def __init__(self):
        self.text = None
        self.closed = False

    def write(self, text):
        self.text = text

    def close(self):
        self.closed = True


class FakeStream:
    def __init__(self, lines):
        self.lines = list(lines)

    def __iter__(self):
        return iter(self.lines)


class BlockingStream:
    def __init__(self):
        self.released = threading.Event()

    def __iter__(self):
        self.released.wait()
        return iter(())

    def release(self):
        self.released.set()


class FakeProcess:
    def __init__(self, lines=(), stderr=(), returncode=0):
        self.stdin = FakeStdin()
        self.stdout = FakeStream(lines)
        self.stderr = FakeStream(stderr)
        self._exit_code = returncode
        self.returncode = None
        self.terminated = False
        self.killed = False
        self.waits = []

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.waits.append(timeout)
        if self.returncode is None:
            self.returncode = -15 if (self.terminated or self.killed) else self._exit_code
        return self.returncode

    def terminate(self):
        self.terminated = True
        if isinstance(self.stdout, BlockingStream):
            self.stdout.release()

    def kill(self):
        self.killed = True


class BlockingProcess(FakeProcess):
    def __init__(self):
        super().__init__()
        self.stdout = BlockingStream()


def _events(session_id, *, text="final answer", error=False):
    return [
        json.dumps({"type": "system", "subtype": "init", "session_id": session_id}) + "\n",
        json.dumps({
            "type": "assistant",
            "session_id": session_id,
            "message": {"content": [{"type": "text", "text": "partial "}]},
        }) + "\n",
        json.dumps({
            "type": "result",
            "subtype": "error_during_execution" if error else "success",
            "is_error": error,
            "result": text,
            "session_id": session_id,
        }) + "\n",
    ]


class ProcessFactory:
    """Builds one fake process per launch; the builder sees the seat's session."""

    def __init__(self, make):
        self.launches = []
        self._make = make
        self._seat = None

    def bind(self, seat):
        self._seat = seat

    def __call__(self, *args, **kwargs):
        self.launches.append((args[0], kwargs))
        return self._make(self._seat)


class ClaudeSeatTests(unittest.TestCase):
    @staticmethod
    def _seat(role, make, directory="."):
        factory = ProcessFactory(make)
        seat = ClaudeCLISeat(SEAT_CONFIGS[role], directory, executable=sys.executable,
                             popen_factory=factory)
        factory.bind(seat)
        return seat, factory

    def test_first_prompt_creates_the_session_and_parses_stream_json(self):
        done = []

        def make(seat):
            process = FakeProcess(_events(seat.session_id))
            done.append(process)
            return process

        seat, factory = self._seat(Role.COMMANDER, make)
        seat.start()
        self.assertEqual(str(uuid.UUID(seat.session_id)), seat.session_id)
        reply = seat.prompt("hello")
        self.assertEqual(reply.text, "final answer")
        self.assertEqual(reply.stop_reason, "end_turn")
        self.assertEqual(reply.session_id, seat.session_id)
        command = factory.launches[0][0]
        self.assertIn("--session-id", command)
        self.assertNotIn("--resume", command)
        self.assertEqual(command[command.index("--model") + 1], "opus")
        self.assertEqual(command[command.index("--effort") + 1], "high")
        self.assertEqual(command[command.index("--permission-mode") + 1], "auto")
        self.assertEqual(done[0].stdin.text, "hello")
        self.assertTrue(done[0].stdin.closed)

    def test_second_prompt_resumes_the_same_session(self):
        seat, factory = self._seat(
            Role.LAND, lambda seat: FakeProcess(_events(seat.session_id)),
        )
        seat.start()
        session = seat.session_id
        seat.prompt("one")
        seat.prompt("two")
        self.assertEqual(seat.session_id, session)
        self.assertIn("--session-id", factory.launches[0][0])
        self.assertIn("--resume", factory.launches[1][0])
        self.assertNotIn("--session-id", factory.launches[1][0])
        second = factory.launches[1][0]
        self.assertEqual(second[second.index("--model") + 1], "sonnet")
        self.assertEqual(second[second.index("--effort") + 1], "max")

    def test_explicit_session_id_is_resumed_and_must_be_a_uuid(self):
        session = str(uuid.uuid4())
        seat, factory = self._seat(Role.AIR, lambda seat: FakeProcess(_events(seat.session_id)))
        self.assertEqual(seat.start(session), session)
        seat.prompt("go")
        self.assertIn("--resume", factory.launches[0][0])
        fresh, _ = self._seat(Role.AIR, lambda seat: FakeProcess())
        with self.assertRaises(ValueError):
            fresh.start("not-a-uuid")

    def test_a_different_returned_session_is_rejected(self):
        seat, _ = self._seat(Role.NAVY, lambda seat: FakeProcess(_events(str(uuid.uuid4()))))
        seat.start()
        with self.assertRaises(ClaudeSeatResponseError):
            seat.prompt("go")

    def test_error_result_is_reported(self):
        session = str(uuid.uuid4())
        seat, _ = self._seat(
            Role.BUILD,
            lambda seat: FakeProcess(_events(session, text="quota exhausted", error=True)),
        )
        seat.start(session)
        with self.assertRaises(ClaudeSeatResponseError) as caught:
            seat.prompt("go")
        self.assertIn("quota exhausted", str(caught.exception))

    def test_failure_without_result_reports_stderr(self):
        seat, _ = self._seat(
            Role.BUILD, lambda seat: FakeProcess(stderr=["not logged in\n"], returncode=1),
        )
        seat.start(str(uuid.uuid4()))
        with self.assertRaises(ClaudeSeatResponseError) as caught:
            seat.prompt("go")
        self.assertIn("not logged in", str(caught.exception))

    def test_timeout_stops_the_process_and_leaves_seat_usable(self):
        blocking = BlockingProcess()
        seat, _ = self._seat(Role.NAVY, lambda seat: blocking)
        seat.start(str(uuid.uuid4()))
        with self.assertRaises(ClaudeSeatTimeoutError):
            seat.prompt("slow", timeout_s=0.05)
        self.assertTrue(blocking.terminated)
        self.assertTrue(seat.started)

    def test_cancel_stops_a_running_prompt(self):
        blocking = BlockingProcess()
        seat, _ = self._seat(Role.LAND, lambda seat: blocking)
        seat.start(str(uuid.uuid4()))
        captured = []
        thread = threading.Thread(target=lambda: captured.append(_capture_prompt(seat)))
        thread.start()
        deadline = time.time() + 2
        while not blocking.terminated and time.time() < deadline:
            seat.cancel()
            time.sleep(0.01)
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertTrue(blocking.terminated)
        self.assertIsInstance(captured[0], ClaudeSeatResponseError)

    def test_close_clears_state_and_missing_executable_is_rejected(self):
        seat, _ = self._seat(Role.COMMANDER, lambda seat: FakeProcess())
        seat.start()
        seat.close()
        self.assertFalse(seat.started)
        missing = os.path.join(tempfile.gettempdir(), "rw-no-such-claude-binary")
        with self.assertRaises(ClaudeSeatConfigurationError):
            ClaudeCLISeat(SEAT_CONFIGS[Role.COMMANDER], ".", executable=missing).start()

    def test_unstarted_seat_refuses_to_prompt(self):
        seat, _ = self._seat(Role.COMMANDER, lambda seat: FakeProcess())
        with self.assertRaises(ClaudeSeatError):
            seat.prompt("go")

    def test_seat_stays_usable_after_a_successful_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            seat, _ = self._seat(
                Role.BUILD, lambda seat: FakeProcess(_events(seat.session_id)), directory,
            )
            session = seat.start()
            seat.prompt("one")
            self.assertTrue(seat.started)
            self.assertEqual(seat.prompt("two").session_id, session)


def _capture_prompt(seat):
    try:
        seat.prompt("blocked")
    except Exception as exc:  # noqa: BLE001 - the test asserts the type
        return exc
    return None


if __name__ == "__main__":
    unittest.main()
