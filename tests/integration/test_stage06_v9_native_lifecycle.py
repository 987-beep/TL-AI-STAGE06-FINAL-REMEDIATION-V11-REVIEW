"""[V9 TWO-PHASE DEAD-WORKER CLEANUP & DETERMINISTIC RECONCILIATION] Stage 06 Tests."""

from __future__ import annotations

import subprocess
import threading
import unittest
from typing import Any, List, Optional

from src.vision.camera import CameraService, CameraState


class _V9GatedStream:
    def __init__(
        self,
        lines: Optional[List[str]] = None,
        eof_gate: Optional[threading.Event] = None,
        close_entered_ev: Optional[threading.Event] = None,
        close_release_ev: Optional[threading.Event] = None,
        fail_close: bool = False,
    ) -> None:
        self._lines = list(lines or [])
        self._eof_gate = eof_gate
        self._close_entered_ev = close_entered_ev
        self._close_release_ev = close_release_ev
        self._fail_close = fail_close
        self.closed = False

    def write(self, data: str) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed file")
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        if self._close_entered_ev is not None:
            self._close_entered_ev.set()
        if self._close_release_ev is not None:
            self._close_release_ev.wait(timeout=3.0)
        if self._fail_close:
            raise OSError("Simulated dead-worker pipe close failure")
        self.closed = True
        if self._eof_gate is not None:
            self._eof_gate.set()

    def __iter__(self):
        for line in self._lines:
            if self.closed:
                break
            yield line
        if self._eof_gate is not None:
            self._eof_gate.wait(timeout=3.0)


class _V9FakeProc:
    def __init__(
        self,
        pid: int = 9501,
        close_entered_ev: Optional[threading.Event] = None,
        close_release_ev: Optional[threading.Event] = None,
        fail_stdout_close: bool = False,
    ) -> None:
        self.pid = pid
        self._rc: Optional[int] = None
        self._eof_ev = threading.Event()
        self.stdin = _V9GatedStream()
        self.stdout = _V9GatedStream(
            lines=[f'{{"event": "ready", "pid": {pid}, "width": 640, "height": 480}}\n'],
            eof_gate=self._eof_ev,
            close_entered_ev=close_entered_ev,
            close_release_ev=close_release_ev,
            fail_close=fail_stdout_close,
        )
        self.stderr = _V9GatedStream(lines=["worker stderr\n"], eof_gate=self._eof_ev)

    def poll(self) -> Optional[int]:
        return self._rc

    def wait(self, timeout: Optional[float] = None) -> int:
        self._eof_ev.set()
        if self._rc is None:
            self._rc = 0
        return self._rc

    def terminate(self) -> None:
        self._rc = -15
        self._eof_ev.set()

    def kill(self) -> None:
        self._rc = -9
        self._eof_ev.set()


class TestStage06V9NativeLifecycle(unittest.TestCase):
    def test_v9_02_deterministic_unexpected_worker_death_two_phase_cleanup(self):
        close_entered = threading.Event()
        close_release = threading.Event()
        p1 = _V9FakeProc(pid=9501, close_entered_ev=close_entered, close_release_ev=close_release)
        cam = CameraService(popen_factory=lambda *a, **kw: p1)

        # 1. Start worker and obtain ACTIVE
        st = cam.enable_camera(True, owner_user_id="alice")
        self.assertEqual(st.state, CameraState.ACTIVE)

        # 2. Capture reader and stderr thread references
        reader = cam._reader_thread
        err_t = cam._stderr_thread
        self.assertIsNotNone(reader)
        self.assertIsNotNone(err_t)

        # 3-4. Kill worker and confirm process exit
        p1.kill()
        p1.wait(timeout=2.0)
        self.assertIsNotNone(p1.poll())

        # 5. Trigger liveness reconciliation concurrently; hold cleanup inside stdout.close()
        rec_res: List[Any] = []
        errs: List[Exception] = []

        def _reconcile_worker() -> None:
            try:
                rec_res.append(cam.get_status())
            except Exception as exc:
                errs.append(exc)

        t_rec = threading.Thread(target=_reconcile_worker)
        t_restart_blocked = None
        restart_errs: List[Exception] = []
        restart_res: List[Any] = []

        def _restart_while_cleaning() -> None:
            try:
                p2 = _V9FakeProc(pid=9502)
                cam._popen_factory = lambda *a, **kw: p2
                restart_res.append(cam.enable_camera(True, owner_user_id="alice", startup_timeout_s=2.0))
            except Exception as exc:
                restart_errs.append(exc)

        try:
            t_rec.start()
            self.assertTrue(close_entered.wait(timeout=2.0))

            # While cleanup is in flight, thread/proc refs must NOT be discarded prematurely
            with cam._lock:
                self.assertTrue(cam._cleanup_in_flight)
                self.assertIs(cam._proc, p1)
                self.assertIs(cam._reader_thread, reader)
                self.assertIs(cam._stderr_thread, err_t)

            # Restart attempted while cleanup is in flight must wait for cleanup to complete
            t_restart_blocked = threading.Thread(target=_restart_while_cleaning)
            t_restart_blocked.start()
        finally:
            close_release.set()
            t_rec.join(timeout=3.0)
            if t_restart_blocked is not None:
                t_restart_blocked.join(timeout=3.0)

        self.assertFalse(t_rec.is_alive())
        self.assertIsNotNone(t_restart_blocked)
        self.assertFalse(t_restart_blocked.is_alive())
        self.assertEqual(errs, [])
        self.assertEqual(restart_errs, [])

        # 6-8. Verify ERROR reported on reconciliation, threads terminated, pipes closed
        self.assertEqual(rec_res[0].state, CameraState.ERROR)
        self.assertFalse(rec_res[0].active)
        self.assertFalse(reader.is_alive())
        self.assertFalse(err_t.is_alive())
        self.assertTrue(p1.stdin.closed)
        self.assertTrue(p1.stdout.closed)
        self.assertTrue(p1.stderr.closed)

        # 11. Restart succeeded only after cleanup completed
        self.assertEqual(restart_res[0].state, CameraState.ACTIVE)
        self.assertEqual(cam.immediate_shutdown(actor_user_id="alice").state, CameraState.OFF)

        # 12. Cleanup failure retains ERROR, preserves refs, and blocks restart
        p3 = _V9FakeProc(pid=9503, fail_stdout_close=True)
        cam_fail = CameraService(popen_factory=lambda *a, **kw: p3)
        self.assertEqual(cam_fail.enable_camera(True, owner_user_id="alice").state, CameraState.ACTIVE)
        p3.kill()
        p3.wait(timeout=2.0)
        st_fail = cam_fail.get_status()
        self.assertEqual(st_fail.state, CameraState.ERROR)
        self.assertIn("stdout.close", st_fail.last_error or "")
        with cam_fail._lock:
            self.assertIs(cam_fail._proc, p3)
        with self.assertRaises(RuntimeError):
            cam_fail.enable_camera(True, owner_user_id="alice")


if __name__ == "__main__":
    unittest.main()
