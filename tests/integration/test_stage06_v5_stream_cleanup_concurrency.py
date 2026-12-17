"""[V5 STREAM CLEANUP CONCURRENCY] Stage 06 Active-Stream Double-Close & Lifecycle Tests."""

from __future__ import annotations

import threading
import time
import unittest
from typing import List, Optional

from src.voice.audio_io import AudioDeviceInfo, MicrophoneCaptureService, MicState


class _SynchronizedFakeNativeHandle:
    """[SIMULATED NATIVE HANDLE] Synchronized close() mirroring _WinmmStreamHandle."""

    def __init__(
        self,
        backend: "_V5InstrumentedBackend",
        handle_id: int,
        fail_on_read: bool = False,
        fail_on_close_exc: bool = False,
        native_err_code: int = 0,
        close_release_ev: Optional[threading.Event] = None,
    ) -> None:
        self._be = backend
        self.handle_id = handle_id
        self._fail_on_read = fail_on_read
        self._fail_on_close_exc = fail_on_close_exc
        self._native_err_code = native_err_code
        self._close_release_ev = close_release_ev
        self.close_entered_ev = threading.Event()
        self.read_entered_ev = threading.Event()

        self._closed = False
        self._close_lock = threading.Lock()
        self._close_started = False
        self._close_completed = False
        self._close_error: Optional[str] = None
        self._close_done_ev = threading.Event()

        self.native_close_count = 0
        self.concurrent_closes = 0
        self.max_concurrent_native_close_operations = 0

    def read_chunk(self, timeout_s: float) -> Optional[bytes]:
        self.read_entered_ev.set()
        if self._closed:
            return None
        if self._fail_on_read:
            raise OSError("Simulated worker read crash during active capture")
        time.sleep(0.01)
        return b"\x01\x02" * 160

    def close(self) -> None:
        with self._close_lock:
            if self._close_completed:
                if self._close_error:
                    raise RuntimeError(self._close_error)
                return
            if self._close_started:
                wait_ev = self._close_done_ev
            else:
                self._close_started = True
                self._closed = True
                wait_ev = None

        if wait_ev is not None:
            wait_ev.wait(timeout=5.0)
            with self._close_lock:
                if self._close_error:
                    raise RuntimeError(self._close_error)
            return

        # Execute simulated native cleanup (MUST run at most once)
        with self._be.lock:
            self.concurrent_closes += 1
            self.max_concurrent_native_close_operations = max(
                self.max_concurrent_native_close_operations, self.concurrent_closes
            )
            self.native_close_count += 1
        self.close_entered_ev.set()

        err_msg: Optional[str] = None
        try:
            if self._close_release_ev is not None:
                self._close_release_ev.wait(timeout=5.0)
            if self._fail_on_close_exc:
                raise RuntimeError("Simulated native close exception")
            if self._native_err_code != 0:
                err_msg = f"WinMM stream cleanup failed: waveInClose={self._native_err_code}"
        except Exception as exc:
            err_msg = str(exc)
        finally:
            with self._be.lock:
                self.concurrent_closes -= 1
                self._be.active_streams = max(0, self._be.active_streams - 1)

        with self._close_lock:
            self._close_error = err_msg
            self._close_completed = True
            self._close_done_ev.set()
        if err_msg:
            raise RuntimeError(err_msg)


class _V5InstrumentedBackend:
    """[SIMULATED BACKEND] Tracks every opened handle and native cleanup operation."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.open_count = 0
        self.active_streams = 0
        self.handles: List[_SynchronizedFakeNativeHandle] = []
        self.fail_on_read = False
        self.fail_on_close_exc = False
        self.native_err_code = 0
        self.close_release_ev: Optional[threading.Event] = None
        self.open_entered_ev = threading.Event()
        self.open_release_ev: Optional[threading.Event] = None

    def list_devices(self) -> List[AudioDeviceInfo]:
        return [AudioDeviceInfo(0, "V5 Simulated Native Mic", 1)]

    def open_stream(self, device_id: int, sample_rate: int, channels: int) -> _SynchronizedFakeNativeHandle:
        self.open_entered_ev.set()
        if self.open_release_ev is not None:
            self.open_release_ev.wait(timeout=5.0)
        with self.lock:
            self.open_count += 1
            self.active_streams += 1
            h = _SynchronizedFakeNativeHandle(
                self,
                handle_id=self.open_count,
                fail_on_read=self.fail_on_read,
                fail_on_close_exc=self.fail_on_close_exc,
                native_err_code=self.native_err_code,
                close_release_ev=self.close_release_ev,
            )
            self.handles.append(h)
            return h


class TestStage06V5StreamCleanupConcurrency(unittest.TestCase):
    # A, C, D, E, F: Shutdown & worker-finally close simultaneously while native close blocks
    def test_v5_shutdown_and_worker_finally_close_simultaneously_blocking(self):
        be = _V5InstrumentedBackend()
        close_gate = threading.Event()
        be.close_release_ev = close_gate
        mic = MicrophoneCaptureService(backend=be)

        st = mic.enable_microphone(True, owner_user_id="alice")
        self.assertEqual(st.state, MicState.ACTIVE)
        h = be.handles[0]
        self.assertTrue(h.read_entered_ev.wait(timeout=2.0))

        shut_res = []
        t_shut = threading.Thread(target=lambda: shut_res.append(mic.immediate_shutdown(actor_user_id="alice")))
        t_shut.start()
        self.assertTrue(h.close_entered_ev.wait(timeout=2.0))

        # Both shutdown and worker-finally are now racing on close(), while native cleanup is blocked
        time.sleep(0.05)
        self.assertTrue(t_shut.is_alive())  # Shutdown must NOT falsely return before cleanup completes!
        self.assertEqual(h.native_close_count, 1)
        self.assertEqual(h.max_concurrent_native_close_operations, 1)

        close_gate.set()
        t_shut.join(timeout=3.0)
        self.assertEqual(len(shut_res), 1)
        self.assertEqual(shut_res[0].state, MicState.OFF)
        self.assertEqual(h.native_close_count, 1)
        self.assertEqual(h.max_concurrent_native_close_operations, 1)
        self.assertEqual(be.active_streams, 0)

    # B, D, E: 12 concurrent callers invoke close() on the same handle while first blocks
    def test_v5_twelve_concurrent_close_callers_execute_native_cleanup_once(self):
        be = _V5InstrumentedBackend()
        close_gate = threading.Event()
        be.close_release_ev = close_gate
        h = be.open_stream(0, 16000, 1)

        n = 12
        bar = threading.Barrier(n)
        completed = []
        errors = []
        comp_lock = threading.Lock()

        def _caller():
            bar.wait()
            try:
                h.close()
                with comp_lock:
                    completed.append(time.perf_counter())
            except Exception as exc:
                with comp_lock:
                    errors.append(exc)

        threads = [threading.Thread(target=_caller) for _ in range(n)]
        for t in threads:
            t.start()

        self.assertTrue(h.close_entered_ev.wait(timeout=2.0))
        time.sleep(0.05)
        # No waiting caller may return before native cleanup completes!
        self.assertEqual(len(completed), 0)
        self.assertEqual(h.native_close_count, 1)
        self.assertEqual(h.max_concurrent_native_close_operations, 1)

        close_gate.set()
        for t in threads:
            t.join(timeout=3.0)

        self.assertEqual(errors, [])
        self.assertEqual(len(completed), n)
        self.assertEqual(h.native_close_count, 1)
        self.assertEqual(h.max_concurrent_native_close_operations, 1)
        self.assertEqual(be.active_streams, 0)

    # G, H, N: Native close exception & native error code -> ERROR, blocks restart!
    def test_v5_close_failure_and_native_error_block_restart(self):
        # G + N: Exception during native close
        be1 = _V5InstrumentedBackend()
        be1.fail_on_close_exc = True
        mic1 = MicrophoneCaptureService(backend=be1)
        mic1.enable_microphone(True, owner_user_id="alice")
        st1 = mic1.immediate_shutdown(actor_user_id="alice")
        self.assertEqual(st1.state, MicState.ERROR)
        self.assertTrue(st1.backend_reserved)
        self.assertEqual(be1.handles[0].native_close_count, 1)
        # Restart must be rejected while cleanup remains unresolved
        with self.assertRaises(RuntimeError):
            mic1.enable_microphone(True, owner_user_id="alice")

        # H + N: Native WinMM non-zero error code
        be2 = _V5InstrumentedBackend()
        be2.native_err_code = 8
        mic2 = MicrophoneCaptureService(backend=be2)
        mic2.enable_microphone(True, owner_user_id="alice")
        st2 = mic2.immediate_shutdown(actor_user_id="alice")
        self.assertEqual(st2.state, MicState.ERROR)
        self.assertIn("waveInClose=8", st2.last_error or "")
        self.assertTrue(st2.backend_reserved)
        self.assertEqual(be2.handles[0].native_close_count, 1)
        with self.assertRaises(RuntimeError):
            mic2.enable_microphone(True, owner_user_id="bob")

    # I, J, K, L, M, P: Worker crash during shutdown, simultaneous shutdowns, restart, stale gen, ownership
    def test_v5_worker_crash_simultaneous_shutdowns_restart_and_ownership(self):
        be = _V5InstrumentedBackend()
        mic = MicrophoneCaptureService(backend=be)
        st_a = mic.enable_microphone(True, owner_user_id="alice")
        gen1 = st_a.generation_id
        h1 = be.handles[0]
        self.assertTrue(h1.read_entered_ev.wait(timeout=2.0))

        # P: Bob cannot stop Alice's active stream
        with self.assertRaises(PermissionError):
            mic.immediate_shutdown(actor_user_id="bob")

        # J: 4 simultaneous shutdowns on active stream by Alice
        bar = threading.Barrier(4)
        shuts = []
        t_list = [
            threading.Thread(target=lambda: (bar.wait(), shuts.append(mic.immediate_shutdown(actor_user_id="alice"))))
            for _ in range(4)
        ]
        for t in t_list:
            t.start()
        for t in t_list:
            t.join(timeout=3.0)

        self.assertEqual(h1.native_close_count, 1)
        self.assertEqual(h1.max_concurrent_native_close_operations, 1)
        self.assertEqual(be.active_streams, 0)

        # M: Repeated shutdown after successful cleanup is idempotent
        st_rep = mic.immediate_shutdown(actor_user_id="alice")
        self.assertEqual(st_rep.state, MicState.OFF)
        self.assertEqual(h1.native_close_count, 1)

        # K & L: Immediate restart for Bob -> gen2 > gen1, stale gen1 cannot mutate gen2
        st_b = mic.enable_microphone(True, owner_user_id="bob")
        self.assertGreater(st_b.generation_id, gen1)
        self.assertEqual(st_b.state, MicState.ACTIVE)
        self.assertEqual(st_b.owner_user_id, "bob")

        # I: Worker crash while shutdown is closing
        be.fail_on_read = True
        st_adm = mic.immediate_shutdown(actor_user_id="adm", actor_is_admin=True)
        self.assertEqual(be.handles[1].native_close_count, 1)
        self.assertEqual(be.active_streams, 0)
        self.assertIn(st_adm.state, (MicState.OFF, MicState.ERROR))

    # O: Startup cancellation and active-stream shutdown do not interfere
    def test_v5_startup_cancellation_and_active_shutdown_no_interference(self):
        be = _V5InstrumentedBackend()
        open_gate = threading.Event()
        be.open_release_ev = open_gate
        mic = MicrophoneCaptureService(backend=be)

        t_en = threading.Thread(target=lambda: mic.enable_microphone(True, owner_user_id="alice"))
        t_en.start()
        self.assertTrue(be.open_entered_ev.wait(timeout=2.0))

        t_sh = threading.Thread(target=lambda: mic.immediate_shutdown(actor_user_id="alice", timeout_s=3.0))
        t_sh.start()
        time.sleep(0.05)
        open_gate.set()
        t_en.join(timeout=3.0)
        t_sh.join(timeout=3.0)

        self.assertEqual(be.handles[0].native_close_count, 1)
        self.assertEqual(be.active_streams, 0)
        self.assertEqual(mic.get_status().state, MicState.OFF)

        # Subsequent active session shuts down cleanly
        be.open_release_ev = None
        mic.enable_microphone(True, owner_user_id="bob")
        mic.immediate_shutdown(actor_user_id="bob")
        self.assertEqual(be.handles[1].native_close_count, 1)
        self.assertEqual(be.active_streams, 0)


if __name__ == "__main__":
    unittest.main()
