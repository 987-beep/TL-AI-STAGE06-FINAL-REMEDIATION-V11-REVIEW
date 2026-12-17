"""[V10 NATIVE PIPE CLEANUP ORDERING & DETERMINISTIC LIFECYCLE] Stage 06 Tests."""

from __future__ import annotations

import threading
import unittest
from typing import Any, List, Optional, Tuple

from src.vision.camera import CameraService, CameraState


class _V10OrderedStream:
    """Thread-safe stream recording every write/flush/close call in exact global order."""

    def __init__(
        self,
        name: str,
        call_log: List[Tuple[str, str]],
        log_lock: threading.Lock,
        lines: Optional[List[str]] = None,
        block_iter_ev: Optional[threading.Event] = None,
        iter_entered_ev: Optional[threading.Event] = None,
        fail_close: bool = False,
        on_close_check: Optional[Any] = None,
    ) -> None:
        self.name = name
        self._log = call_log
        self._lock = log_lock
        self._lines = list(lines or [])
        self._block_iter_ev = block_iter_ev
        self._iter_entered_ev = iter_entered_ev
        self._fail_close = fail_close
        self._on_close_check = on_close_check
        self.closed = False
        self.close_count = 0

    def write(self, data: str) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed file")
        with self._lock:
            self._log.append((self.name, f"write:{data.strip()}"))
        return len(data)

    def flush(self) -> None:
        with self._lock:
            self._log.append((self.name, "flush"))

    def close(self) -> None:
        if self._on_close_check is not None:
            self._on_close_check(self.name)
        with self._lock:
            self.close_count += 1
            self._log.append((self.name, "close"))
        if self._fail_close:
            raise OSError(f"Simulated {self.name} close failure")
        self.closed = True

    def __iter__(self):
        for line in self._lines:
            if self.closed:
                break
            yield line
        if self._iter_entered_ev is not None:
            self._iter_entered_ev.set()
        if self._block_iter_ev is not None:
            self._block_iter_ev.wait(timeout=3.0)


class _V10OrderedProc:
    def __init__(
        self,
        pid: int = 9601,
        out_block_ev: Optional[threading.Event] = None,
        out_entered_ev: Optional[threading.Event] = None,
        err_block_ev: Optional[threading.Event] = None,
        err_entered_ev: Optional[threading.Event] = None,
        fail_stdout_close: bool = False,
        on_close_check: Optional[Any] = None,
    ) -> None:
        self.pid = pid
        self._rc: Optional[int] = None
        self.log_lock = threading.Lock()
        self.call_log: List[Tuple[str, str]] = []
        self._default_eof_ev = threading.Event()
        self.stdin = _V10OrderedStream("stdin", self.call_log, self.log_lock, on_close_check=on_close_check)
        self.stdout = _V10OrderedStream(
            "stdout",
            self.call_log,
            self.log_lock,
            lines=[f'{{"event": "ready", "pid": {pid}, "width": 640, "height": 480}}\n'],
            block_iter_ev=out_block_ev or self._default_eof_ev,
            iter_entered_ev=out_entered_ev,
            fail_close=fail_stdout_close,
            on_close_check=on_close_check,
        )
        self.stderr = _V10OrderedStream(
            "stderr",
            self.call_log,
            self.log_lock,
            lines=["stderr ready\n"],
            block_iter_ev=err_block_ev or self._default_eof_ev,
            iter_entered_ev=err_entered_ev,
            on_close_check=on_close_check,
        )

    def poll(self) -> Optional[int]:
        return self._rc

    def wait(self, timeout: Optional[float] = None) -> int:
        with self.log_lock:
            self.call_log.append(("proc", "wait"))
        self._default_eof_ev.set()
        if self._rc is None:
            self._rc = 0
        return self._rc

    def terminate(self) -> None:
        with self.log_lock:
            self.call_log.append(("proc", "terminate"))
        self._default_eof_ev.set()
        self._rc = -15

    def kill(self) -> None:
        with self.log_lock:
            self.call_log.append(("proc", "kill"))
        self._default_eof_ev.set()
        self._rc = -9


class TestStage06V10NativeLifecycle(unittest.TestCase):
    # Scenarios A, B, C, D, I: STOP+flush -> wait -> reader/stderr exit -> stdin/stdout/stderr close once
    def test_v10_r2_a_b_c_d_i_pipe_cleanup_ordering_and_blocked_threads(self):
        out_block = threading.Event()
        out_entered = threading.Event()
        err_block = threading.Event()
        err_entered = threading.Event()
        close_while_alive: List[str] = []

        p = _V10OrderedProc(
            pid=9601,
            out_block_ev=out_block,
            out_entered_ev=out_entered,
            err_block_ev=err_block,
            err_entered_ev=err_entered,
        )
        cam = CameraService(popen_factory=lambda *a, **kw: p)
        cam._on_join_phase_ev = threading.Event()
        st = cam.enable_camera(True, owner_user_id="alice")
        self.assertEqual(st.state, CameraState.ACTIVE)
        reader = cam._reader_thread
        err_t = cam._stderr_thread
        self.assertTrue(out_entered.wait(timeout=2.0))
        self.assertTrue(err_entered.wait(timeout=2.0))

        close_callbacks: List[str] = []

        def _check_threads_dead(stream_name: str) -> None:
            close_callbacks.append(stream_name)
            if (reader is not None and reader.is_alive()) or (err_t is not None and err_t.is_alive()):
                close_while_alive.append(stream_name)

        p.stdin._on_close_check = _check_threads_dead
        p.stdout._on_close_check = _check_threads_dead
        p.stderr._on_close_check = _check_threads_dead

        sh_res: List[Any] = []
        sh_errs: List[Exception] = []

        def _do_shutdown() -> None:
            try:
                sh_res.append(cam.immediate_shutdown(actor_user_id="alice", timeout_s=3.0))
            except Exception as exc:
                sh_errs.append(exc)

        t_sh = threading.Thread(target=_do_shutdown)
        try:
            t_sh.start()
            # Deterministic handshake: shutdown has sent STOP, flushed, confirmed proc exit, and reached join phase
            self.assertTrue(cam._on_join_phase_ev.wait(timeout=2.0))
            self.assertTrue(reader.is_alive())
            self.assertTrue(err_t.is_alive())
            self.assertFalse(p.stdin.closed)
            self.assertFalse(p.stdout.closed)
            self.assertFalse(p.stderr.closed)
            self.assertEqual(p.stdin.close_count, 0)
            self.assertEqual(p.stdout.close_count, 0)
            self.assertEqual(p.stderr.close_count, 0)
            self.assertEqual(close_callbacks, [])
        finally:
            out_block.set()
            err_block.set()
            t_sh.join(timeout=3.0)

        self.assertFalse(t_sh.is_alive())
        self.assertEqual(sh_errs, [])
        self.assertEqual(sh_res[0].state, CameraState.OFF)
        self.assertEqual(close_while_alive, [])
        self.assertFalse(reader.is_alive())
        self.assertFalse(err_t.is_alive())

        # Verify exact call order: STOP -> flush -> wait -> close(stdin, stdout, stderr) each once
        ops = [f"{s}:{op}" for s, op in p.call_log]
        self.assertLess(ops.index("stdin:write:STOP"), ops.index("stdin:flush"))
        self.assertLess(ops.index("stdin:flush"), ops.index("proc:wait"))
        self.assertLess(ops.index("proc:wait"), ops.index("stdin:close"))
        self.assertLess(ops.index("proc:wait"), ops.index("stdout:close"))
        self.assertLess(ops.index("proc:wait"), ops.index("stderr:close"))
        self.assertEqual(p.stdin.close_count, 1)
        self.assertEqual(p.stdout.close_count, 1)
        self.assertEqual(p.stderr.close_count, 1)
        self.assertTrue(p.stdin.closed and p.stdout.closed and p.stderr.closed)

    # Scenarios E, G: Cleanup failure retains ERROR, unresolved refs, and blocks restart
    def test_v10_r2_e_g_cleanup_failure_retains_error_refs_and_blocks_restart(self):
        p = _V10OrderedProc(pid=9610, fail_stdout_close=True)
        cam = CameraService(popen_factory=lambda *a, **kw: p)
        self.assertEqual(cam.enable_camera(True, owner_user_id="alice").state, CameraState.ACTIVE)
        p.kill()
        p.wait(timeout=2.0)

        st_err = cam.get_status()
        self.assertEqual(st_err.state, CameraState.ERROR)
        self.assertIn("stdout.close", st_err.last_error or "")
        with cam._lock:
            self.assertIs(cam._proc, p)
        with self.assertRaises(RuntimeError):
            cam.enable_camera(True, owner_user_id="alice")
        self.assertEqual(cam.immediate_shutdown(actor_user_id="alice").state, CameraState.ERROR)

    # Scenarios F, H: Restart blocked with observable handshake; concurrent shutdown + reconcile no false OFF
    def test_v10_r2_f_h_restart_handshake_and_concurrent_shutdown_reconcile(self):
        out_block = threading.Event()
        out_entered = threading.Event()
        err_block = threading.Event()
        err_entered = threading.Event()
        p1 = _V10OrderedProc(
            pid=9620,
            out_block_ev=out_block,
            out_entered_ev=out_entered,
            err_block_ev=err_block,
            err_entered_ev=err_entered,
        )
        popen_calls = {"n": 0}

        def _factory(*a, **kw):
            popen_calls["n"] += 1
            if popen_calls["n"] == 1:
                return p1
            return _V10OrderedProc(pid=9621)

        cam = CameraService(popen_factory=_factory)
        cam._on_cleanup_wait_ev = threading.Event()
        self.assertEqual(cam.enable_camera(True, owner_user_id="alice").state, CameraState.ACTIVE)
        self.assertTrue(out_entered.wait(timeout=2.0))
        self.assertTrue(err_entered.wait(timeout=2.0))

        # Kill worker; start reconciliation (blocks joining reader/stderr)
        p1.kill()
        p1.wait(timeout=2.0)

        rec_res, rec_errs = [], []
        rst_res, rst_errs = [], []
        sh_res, sh_errs = [], []

        def _rec_worker():
            try:
                rec_res.append(cam.get_status())
            except Exception as exc:
                rec_errs.append(exc)

        def _rst_worker():
            try:
                rst_res.append(cam.enable_camera(True, owner_user_id="alice", startup_timeout_s=3.0))
            except Exception as exc:
                rst_errs.append(exc)

        def _sh_worker():
            try:
                sh_res.append(cam.immediate_shutdown(actor_user_id="alice", timeout_s=0.15))
            except Exception as exc:
                sh_errs.append(exc)

        t_rec = threading.Thread(target=_rec_worker)
        t_rst = threading.Thread(target=_rst_worker)
        t_sh = threading.Thread(target=_sh_worker)
        try:
            t_rec.start()
            t_rst.start()
            # Observable handshake proving restart thread actually entered cleanup wait
            self.assertTrue(cam._on_cleanup_wait_ev.wait(timeout=2.0))
            # While cleanup is blocked, no replacement process may be created
            self.assertEqual(popen_calls["n"], 1)
            self.assertTrue(t_rst.is_alive())

            # Concurrent shutdown with short timeout must NOT report false OFF while cleanup is in flight
            t_sh.start()
            t_sh.join(timeout=2.0)
            self.assertFalse(t_sh.is_alive())
            self.assertEqual(sh_errs, [])
            self.assertNotEqual(sh_res[0].state, CameraState.OFF)
            self.assertEqual(popen_calls["n"], 1)
        finally:
            out_block.set()
            err_block.set()
            t_rec.join(timeout=3.0)
            t_rst.join(timeout=3.0)

        self.assertFalse(t_rec.is_alive())
        self.assertFalse(t_rst.is_alive())
        self.assertEqual(rec_errs, [])
        self.assertEqual(rst_errs, [])
        self.assertEqual(rec_res[0].state, CameraState.ERROR)
        self.assertEqual(popen_calls["n"], 2)
        self.assertEqual(rst_res[0].state, CameraState.ACTIVE)
        self.assertEqual(cam.immediate_shutdown(actor_user_id="alice").state, CameraState.OFF)


if __name__ == "__main__":
    unittest.main()
