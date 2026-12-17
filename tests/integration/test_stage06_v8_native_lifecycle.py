"""[V8 CAMERA PIPE CLEANUP, PROVEN LOCK OVERLAP & ACTUAL ALLOC ROLLBACK] Stage 06 Tests."""

from __future__ import annotations

import os
import subprocess
import threading
import unittest
from typing import Any, List, Optional

from src.config.scratch import scratch_temp_dir
from src.vision.biometric_vault import BiometricVault
from src.vision.camera import CameraService, CameraState
from src.voice.audio_io import (
    MMSYSERR_NOERROR,
    MicrophoneCaptureService,
    MicState,
    PoisonedBackendError,
    WinmmCaptureBackend,
)
from tests.integration.test_stage06_v7_native_lifecycle import _V7InstrumentedWinmmAPI


class _TrackableStream:
    def __init__(self, lines: Optional[List[str]] = None, gate: Optional[threading.Event] = None, fail_close: bool = False) -> None:
        self._lines = list(lines or [])
        self._gate = gate
        self._fail_close = fail_close
        self.closed = False
        self.close_calls = 0

    def write(self, data: str) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed file")
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.close_calls += 1
        if self._fail_close:
            raise OSError("Simulated stream close failure")
        self.closed = True
        if self._gate is not None:
            self._gate.set()

    def __iter__(self):
        for line in self._lines:
            if self.closed:
                break
            yield line
        if self._gate is not None:
            self._gate.wait(timeout=3.0)


class _V8TrackableProc:
    def __init__(
        self,
        pid: int = 9401,
        emit_ready: bool = True,
        ignore_stop: bool = False,
        fail_terminate: bool = False,
        fail_stdout_close: bool = False,
    ) -> None:
        self.pid = pid
        self._rc: Optional[int] = None
        self._ignore_stop = ignore_stop
        self._fail_terminate = fail_terminate
        self.terminated = False
        self.killed = False
        self._stop_ev = threading.Event()
        lines = [f'{{"event": "ready", "pid": {pid}, "width": 640, "height": 480}}\n'] if emit_ready else []
        self.stdin = _TrackableStream()
        self.stdout = _TrackableStream(lines=lines, gate=self._stop_ev, fail_close=fail_stdout_close)
        self.stderr = _TrackableStream(lines=["stderr test line\n"], gate=self._stop_ev)

    def poll(self) -> Optional[int]:
        return self._rc

    def wait(self, timeout: Optional[float] = None) -> int:
        if (self._ignore_stop and not self.killed and not (self.terminated and not self._fail_terminate)) or (
            self._fail_terminate and not self.killed
        ):
            raise subprocess.TimeoutExpired("fake_cam", timeout or 0.5)
        self._stop_ev.set()
        if self._rc is None:
            self._rc = 0
        return self._rc

    def terminate(self) -> None:
        self.terminated = True
        if not self._fail_terminate:
            self._stop_ev.set()
            self._rc = -15

    def kill(self) -> None:
        self.killed = True
        self._stop_ev.set()
        self._rc = -9


class TestStage06V8NativeLifecycle(unittest.TestCase):
    # --- V8-01: Discovery returns backend diagnostics and worker never fakes ACTIVE ---
    def test_v8_01_camera_discovery_diagnostics_and_worker_error(self):
        cam = CameraService()
        diag = cam.diagnose_cameras()
        self.assertIn("cameras", diag)
        self.assertIn("diagnostics", diag)
        # Worker that exits with error before ready must stay ERROR (never ACTIVE)
        proc = _V8TrackableProc(pid=9400, emit_ready=False)
        proc._rc = 3
        cam_err = CameraService(popen_factory=lambda *a, **kw: proc)
        st = cam_err.enable_camera(True, owner_user_id="alice", startup_timeout_s=2.0)
        self.assertEqual(st.state, CameraState.ERROR)
        self.assertFalse(st.active)
        cam_err.immediate_shutdown(actor_user_id="alice")
        self.assertTrue(proc.stdin.closed)
        self.assertTrue(proc.stdout.closed)
        self.assertTrue(proc.stderr.closed)

    # --- V8-02: Cancelled Popen closes all pipes & restart succeeds ---
    def test_v8_02_cancelled_popen_closes_all_pipes_and_restarts_cleanly(self):
        popen_entered = threading.Event()
        popen_release = threading.Event()
        spawned: List[_V8TrackableProc] = []

        def _blocked_popen(*a, **kw):
            popen_entered.set()
            popen_release.wait(timeout=3.0)
            p = _V8TrackableProc(pid=9410, ignore_stop=True)
            spawned.append(p)
            return p

        cam = CameraService(popen_factory=_blocked_popen)
        errs: List[Exception] = []
        en_res: List[Any] = []
        sh_res: List[Any] = []

        def _en_worker() -> None:
            try:
                en_res.append(cam.enable_camera(True, owner_user_id="alice"))
            except Exception as exc:
                errs.append(exc)

        def _sh_worker() -> None:
            try:
                sh_res.append(cam.immediate_shutdown(actor_user_id="alice", timeout_s=2.0))
            except Exception as exc:
                errs.append(exc)

        t_en = threading.Thread(target=_en_worker)
        t_sh = threading.Thread(target=_sh_worker)
        try:
            t_en.start()
            self.assertTrue(popen_entered.wait(timeout=2.0))
            t_sh.start()
            self.assertNotEqual(cam.get_status().state, CameraState.OFF)
        finally:
            popen_release.set()
            t_en.join(timeout=3.0)
            t_sh.join(timeout=3.0)

        self.assertFalse(t_en.is_alive())
        self.assertFalse(t_sh.is_alive())
        self.assertEqual(errs, [])
        self.assertEqual(len(spawned), 1)
        p = spawned[0]
        self.assertTrue(p.terminated or p.killed)
        self.assertIsNotNone(p.poll())
        self.assertTrue(p.stdin.closed)
        self.assertTrue(p.stdout.closed)
        self.assertTrue(p.stderr.closed)
        self.assertEqual(cam.get_status().state, CameraState.OFF)

        # Restart succeeds only after cleanup
        p2 = _V8TrackableProc(pid=9411)
        cam._popen_factory = lambda *a, **kw: p2
        st2 = cam.enable_camera(True, owner_user_id="alice")
        self.assertEqual(st2.state, CameraState.ACTIVE)
        st_off = cam.immediate_shutdown(actor_user_id="alice")
        self.assertEqual(st_off.state, CameraState.OFF)
        self.assertTrue(p2.stdin.closed and p2.stdout.closed and p2.stderr.closed)

    # --- V8-02: Terminate fails -> kill escalation, thread joins, idempotent cleanup ---
    def test_v8_02_terminate_fails_kill_escalation_joins_threads_and_closes_pipes(self):
        proc = _V8TrackableProc(pid=9420, ignore_stop=True, fail_terminate=True)
        cam = CameraService(popen_factory=lambda *a, **kw: proc)
        st = cam.enable_camera(True, owner_user_id="alice")
        self.assertEqual(st.state, CameraState.ACTIVE)

        reader = cam._reader_thread
        err_t = cam._stderr_thread
        st_off = cam.immediate_shutdown(actor_user_id="alice", timeout_s=1.0)
        self.assertEqual(st_off.state, CameraState.OFF)
        self.assertTrue(proc.terminated)
        self.assertTrue(proc.killed)
        self.assertIsNotNone(proc.poll())
        self.assertFalse(reader.is_alive())
        self.assertFalse(err_t.is_alive())
        self.assertTrue(proc.stdin.closed)
        self.assertTrue(proc.stdout.closed)
        self.assertTrue(proc.stderr.closed)

        # Idempotent second shutdown
        st_off2 = cam.immediate_shutdown(actor_user_id="alice")
        self.assertEqual(st_off2.state, CameraState.OFF)

    def test_v8_02_pipe_close_failure_retains_error_state(self):
        proc = _V8TrackableProc(pid=9425, fail_stdout_close=True)
        cam = CameraService(popen_factory=lambda *a, **kw: proc)
        self.assertEqual(cam.enable_camera(True, owner_user_id="alice").state, CameraState.ACTIVE)
        st_err = cam.immediate_shutdown(actor_user_id="alice")
        self.assertEqual(st_err.state, CameraState.ERROR)
        self.assertIn("stdout.close", st_err.last_error or "")

    # --- V8-04: BiometricVault proven lock overlap with close() ---
    def test_v8_04_biometric_vault_proven_lock_overlap_with_close(self):
        with scratch_temp_dir(prefix="v8_bio_") as d:
            db_path = os.path.join(d, "vault.sqlite")
            dek_path = os.path.join(d, "vault.dpapi")
            vault = BiometricVault(db_path, dek_path=dek_path)
            vault.enroll("u_keep", [0.1] * 128, explicit_consent=True, modality="face")
            vault.enroll("u_rev", [0.2] * 128, explicit_consent=True, modality="face")
            vault.revoke_and_delete("u_rev", modality="face")

            in_critical_ev = threading.Event()
            release_critical_ev = threading.Event()
            close_started_ev = threading.Event()
            close_done_ev = threading.Event()
            errs: List[Exception] = []

            def _hook(op_name: str) -> None:
                if op_name == "enroll":
                    in_critical_ev.set()
                    release_critical_ev.wait(timeout=3.0)

            vault._lock_hook = _hook

            def _do_enroll():
                try:
                    vault.enroll("u_overlap", [0.5] * 128, explicit_consent=True, modality="face")
                except Exception as exc:
                    errs.append(exc)

            def _do_close():
                try:
                    close_started_ev.set()
                    vault.close()
                except Exception as exc:
                    errs.append(exc)
                finally:
                    close_done_ev.set()

            t_enr = threading.Thread(target=_do_enroll)
            t_cls = threading.Thread(target=_do_close)
            try:
                t_enr.start()
                self.assertTrue(in_critical_ev.wait(timeout=2.0))
                t_cls.start()
                self.assertTrue(close_started_ev.wait(timeout=2.0))
                # Prove close() is blocked waiting on enroll() holding self._lock
                self.assertFalse(close_done_ev.is_set())
            finally:
                release_critical_ev.set()
                t_enr.join(timeout=3.0)
                t_cls.join(timeout=3.0)

            self.assertFalse(t_enr.is_alive())
            self.assertFalse(t_cls.is_alive())
            self.assertEqual(errs, [])
            self.assertTrue(close_done_ev.is_set())

            with self.assertRaises(RuntimeError):
                vault.get_all_active_templates("face")
            with self.assertRaises(RuntimeError):
                vault.rotate_key()

            v2 = BiometricVault(db_path, dek_path=dek_path)
            faces = v2.get_all_active_templates("face")
            self.assertIn("u_keep", faces)
            self.assertIn("u_overlap", faces)
            self.assertNotIn("u_rev", faces)
            v2.close()

    # --- V8-05: Actual MemoryError allocation failure after waveInOpen() ---
    def test_v8_05_actual_memory_error_alloc_after_open_rolls_back_and_poisons(self):
        api = _V7InstrumentedWinmmAPI()
        alloc_calls = {"n": 0}

        def _oom_on_second(size: int):
            alloc_calls["n"] += 1
            if alloc_calls["n"] == 2:
                raise MemoryError("Simulated OOM after waveInOpen")
            import ctypes
            return ctypes.create_string_buffer(size)

        be = WinmmCaptureBackend(winmm_api=api, buffer_factory=_oom_on_second)
        with self.assertRaises(MemoryError):
            be.open_stream(0, 16000, 1)
        self.assertEqual(api.in_open_count, 1)
        self.assertEqual(api.in_close_count, 1)
        self.assertEqual(api.in_unprepare_count, 0)
        self.assertEqual(api.in_active_handles, 0)

        # Cleanup failure during MemoryError rollback -> PoisonedBackendError & blocks restart
        api2 = _V7InstrumentedWinmmAPI()
        api2.fail_in_close_rc = 7
        alloc_calls2 = {"n": 0}

        def _oom_on_second_2(size: int):
            alloc_calls2["n"] += 1
            if alloc_calls2["n"] == 2:
                raise MemoryError("Simulated OOM after waveInOpen")
            import ctypes
            return ctypes.create_string_buffer(size)

        mic = MicrophoneCaptureService(backend=WinmmCaptureBackend(winmm_api=api2, buffer_factory=_oom_on_second_2))
        with self.assertRaises(PoisonedBackendError):
            mic.enable_microphone(True, owner_user_id="alice")
        st = mic.get_status()
        self.assertEqual(st.state, MicState.ERROR)
        self.assertTrue(st.backend_reserved)
        with self.assertRaises(RuntimeError):
            mic.enable_microphone(True, owner_user_id="alice")


if __name__ == "__main__":
    unittest.main()
