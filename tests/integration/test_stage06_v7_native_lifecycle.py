"""[V7 DETERMINISTIC NATIVE LIFECYCLE, PLAYBACK, BIOMETRIC & CAMERA RACES] Stage 06 Tests."""

from __future__ import annotations

import ctypes
import io
import os
import subprocess
import threading
import unittest
import wave
from typing import Any, List, Optional, Tuple

from src.config.scratch import scratch_temp_dir
from src.vision.biometric_vault import BiometricVault
from src.vision.camera import CameraService, CameraState
from src.voice.audio_io import (
    MMSYSERR_NOERROR,
    WHDR_DONE,
    AudioPlaybackService,
    MicrophoneCaptureService,
    MicState,
    PlaybackState,
    PoisonedBackendError,
    WinmmCaptureBackend,
    _WinmmStreamHandle,
)


class _V7InstrumentedWinmmAPI:
    """Thread-safe instrumented fake WinMM API with deterministic Event gates and call ordering."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.call_log: List[Tuple[str, int]] = []

        # Per-hwo native concurrency tracking (must never exceed 1)
        self.out_concurrent_ops = 0
        self.out_max_concurrent_ops = 0
        self.out_open_count = 0
        self.out_prepare_count = 0
        self.out_write_count = 0
        self.out_reset_count = 0
        self.out_unprepare_count = 0
        self.out_close_count = 0
        self.out_active_handles: set[int] = set()
        self.out_prepared_handles: set[int] = set()
        self.out_teardown_started = False
        self.out_native_after_teardown = False

        # Failure injection
        self.fail_out_open_rc = 0
        self.fail_out_prepare_rc = 0
        self.fail_out_write_rc = 0
        self.fail_out_reset_rc = 0
        self.fail_out_unprepare_rc = 0
        self.fail_out_close_rc = 0

        # Deterministic Event gates
        self.prepare_entered_ev = threading.Event()
        self.prepare_release_ev: Optional[threading.Event] = None
        self.write_entered_ev = threading.Event()
        self.write_release_ev: Optional[threading.Event] = None
        self.reset_entered_ev = threading.Event()
        self.reset_release_ev: Optional[threading.Event] = None
        self.unprepare_entered_ev = threading.Event()
        self.unprepare_release_ev: Optional[threading.Event] = None
        self.close_entered_ev = threading.Event()
        self.close_release_ev: Optional[threading.Event] = None
        self.out_done_ev = threading.Event()

        # waveIn tracking for V7-06
        self.in_open_count = 0
        self.in_prepare_count = 0
        self.in_unprepare_count = 0
        self.in_close_count = 0
        self.in_active_handles = 0
        self.fail_in_prepare_on_call = 0
        self.fail_in_close_rc = 0

    def _enter_out_op(self, op: str, handle: int, is_teardown: bool = False) -> None:
        with self.lock:
            self.call_log.append((op, handle))
            if is_teardown:
                self.out_teardown_started = True
            elif self.out_teardown_started and op in ("waveOutPrepareHeader", "waveOutWrite", "waveOutReset"):
                self.out_native_after_teardown = True
            self.out_concurrent_ops += 1
            if self.out_concurrent_ops > self.out_max_concurrent_ops:
                self.out_max_concurrent_ops = self.out_concurrent_ops

    def _exit_out_op(self) -> None:
        with self.lock:
            self.out_concurrent_ops -= 1

    # --- waveOut ---
    def waveOutGetNumDevs(self) -> int:
        return 1

    def waveOutGetDevCapsW(self, dev_id: int, caps: Any, size: int) -> int:
        caps._obj.szPname = "V7 Instrumented Speaker"
        caps._obj.wChannels = 2
        return MMSYSERR_NOERROR

    def waveOutOpen(self, phwo: Any, dev_id: int, pwfx: Any, cb: int, inst: int, flags: int) -> int:
        if self.fail_out_open_rc != 0:
            return self.fail_out_open_rc
        with self.lock:
            self.out_open_count += 1
            h = 2000 + self.out_open_count
            phwo._obj.value = h
            self.out_active_handles.add(h)
            self.out_teardown_started = False
            self.call_log.append(("waveOutOpen", h))
        return MMSYSERR_NOERROR

    def waveOutPrepareHeader(self, hwo: Any, phdr: Any, size: int) -> int:
        h = int(hwo.value or 0)
        self._enter_out_op("waveOutPrepareHeader", h)
        try:
            self.prepare_entered_ev.set()
            if self.prepare_release_ev is not None:
                self.prepare_release_ev.wait(timeout=3.0)
            with self.lock:
                self.out_prepare_count += 1
                if self.fail_out_prepare_rc != 0:
                    return self.fail_out_prepare_rc
                self.out_prepared_handles.add(h)
            return MMSYSERR_NOERROR
        finally:
            self._exit_out_op()

    def waveOutWrite(self, hwo: Any, phdr: Any, size: int) -> int:
        h = int(hwo.value or 0)
        self._enter_out_op("waveOutWrite", h)
        try:
            self.write_entered_ev.set()
            if self.write_release_ev is not None:
                self.write_release_ev.wait(timeout=3.0)
            with self.lock:
                self.out_write_count += 1
                if self.fail_out_write_rc != 0:
                    return self.fail_out_write_rc
            if self.out_done_ev.is_set():
                phdr._obj.dwFlags |= WHDR_DONE
            return MMSYSERR_NOERROR
        finally:
            self._exit_out_op()

    def waveOutReset(self, hwo: Any) -> int:
        h = int(hwo.value or 0)
        self._enter_out_op("waveOutReset", h)
        try:
            self.reset_entered_ev.set()
            if self.reset_release_ev is not None:
                self.reset_release_ev.wait(timeout=3.0)
            with self.lock:
                self.out_reset_count += 1
                if self.fail_out_reset_rc != 0:
                    return self.fail_out_reset_rc
            return MMSYSERR_NOERROR
        finally:
            self._exit_out_op()

    def waveOutUnprepareHeader(self, hwo: Any, phdr: Any, size: int) -> int:
        h = int(hwo.value or 0)
        self._enter_out_op("waveOutUnprepareHeader", h, is_teardown=True)
        try:
            self.unprepare_entered_ev.set()
            if self.unprepare_release_ev is not None:
                self.unprepare_release_ev.wait(timeout=3.0)
            with self.lock:
                self.out_unprepare_count += 1
                self.out_prepared_handles.discard(h)
                if self.fail_out_unprepare_rc != 0:
                    return self.fail_out_unprepare_rc
            return MMSYSERR_NOERROR
        finally:
            self._exit_out_op()

    def waveOutClose(self, hwo: Any) -> int:
        h = int(hwo.value or 0)
        self._enter_out_op("waveOutClose", h, is_teardown=True)
        try:
            self.close_entered_ev.set()
            if self.close_release_ev is not None:
                self.close_release_ev.wait(timeout=3.0)
            with self.lock:
                self.out_close_count += 1
                self.out_active_handles.discard(h)
                if self.fail_out_close_rc != 0:
                    return self.fail_out_close_rc
            return MMSYSERR_NOERROR
        finally:
            self._exit_out_op()

    # --- waveIn (V7-06) ---
    def waveInGetNumDevs(self) -> int:
        return 1

    def waveInGetDevCapsW(self, dev_id: int, caps: Any, size: int) -> int:
        caps._obj.szPname = "V7 Instrumented Mic"
        caps._obj.wChannels = 1
        return MMSYSERR_NOERROR

    def waveInOpen(self, phwi: Any, dev_id: int, pwfx: Any, cb: int, inst: int, flags: int) -> int:
        with self.lock:
            self.in_open_count += 1
            self.in_active_handles += 1
            phwi._obj.value = 1000 + self.in_open_count
        return MMSYSERR_NOERROR

    def waveInPrepareHeader(self, hwi: Any, phdr: Any, size: int) -> int:
        with self.lock:
            self.in_prepare_count += 1
            if self.fail_in_prepare_on_call and self.in_prepare_count == self.fail_in_prepare_on_call:
                return 11
        return MMSYSERR_NOERROR

    def waveInAddBuffer(self, hwi: Any, phdr: Any, size: int) -> int:
        return MMSYSERR_NOERROR

    def waveInStart(self, hwi: Any) -> int:
        return MMSYSERR_NOERROR

    def waveInStop(self, hwi: Any) -> int:
        return MMSYSERR_NOERROR

    def waveInReset(self, hwi: Any) -> int:
        return MMSYSERR_NOERROR

    def waveInUnprepareHeader(self, hwi: Any, phdr: Any, size: int) -> int:
        with self.lock:
            self.in_unprepare_count += 1
        return MMSYSERR_NOERROR

    def waveInClose(self, hwi: Any) -> int:
        with self.lock:
            self.in_close_count += 1
            self.in_active_handles = max(0, self.in_active_handles - 1)
            if self.fail_in_close_rc != 0:
                return self.fail_in_close_rc
        return MMSYSERR_NOERROR


class _V7FakeCameraProc:
    def __init__(self, pid: int = 9201, ignore_stop: bool = False) -> None:
        self.pid = pid
        self._rc: Optional[int] = None
        self._ignore_stop = ignore_stop
        self.terminated = False
        self.killed = False
        self.stdin = io.StringIO()
        self._stop_ev = threading.Event()
        self.stdout = self._iter_stdout()
        self.stderr = iter([])

    def _iter_stdout(self):
        yield f'{{"event": "ready", "pid": {self.pid}, "width": 640, "height": 480}}\n'
        self._stop_ev.wait(timeout=3.0)

    def poll(self) -> Optional[int]:
        return self._rc

    def wait(self, timeout: Optional[float] = None) -> int:
        if self._ignore_stop and not (self.terminated or self.killed):
            raise subprocess.TimeoutExpired("fake_cam", timeout or 1.0)
        self._stop_ev.set()
        if self._rc is None:
            self._rc = 0
        return self._rc

    def terminate(self) -> None:
        self.terminated = True
        self._stop_ev.set()
        self._rc = -15

    def kill(self) -> None:
        self.killed = True
        self._stop_ev.set()
        self._rc = -9


def _make_wav(directory: str, name: str = "tone.wav") -> str:
    p = os.path.join(directory, name)
    with wave.open(p, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x01\x00" * 1600)
    return p


class TestStage06V7NativeLifecycle(unittest.TestCase):
    # --- V7-02: Actual AudioPlaybackService deterministic race tests ---
    def test_v7_02_stop_during_blocked_prepare_header(self):
        with scratch_temp_dir(prefix="v7_pb_") as d:
            wav_p = _make_wav(d)
            api = _V7InstrumentedWinmmAPI()
            api.prepare_release_ev = threading.Event()
            pb = AudioPlaybackService(winmm_api=api)
            pb._on_reset_waiting_ev = threading.Event()

            res, errs = [], []
            def _run_play():
                try:
                    res.append(pb.play_wav(wav_p))
                except Exception as exc:
                    errs.append(exc)
            def _run_stop():
                try:
                    stop_res.append(pb.stop_playback())
                except Exception as exc:
                    errs.append(exc)
                finally:
                    stop_done.set()

            stop_done = threading.Event()
            stop_res = []
            t_play = threading.Thread(target=_run_play)
            t_stop = threading.Thread(target=_run_stop)
            try:
                t_play.start()
                self.assertTrue(api.prepare_entered_ev.wait(timeout=2.0))
                t_stop.start()
                # Prove stop_playback() actually entered _PlaybackSession.request_reset() before releasing prepare
                self.assertTrue(pb._on_reset_waiting_ev.wait(timeout=2.0))
                self.assertFalse(stop_done.is_set())
            finally:
                api.prepare_release_ev.set()
                t_play.join(timeout=3.0)
                t_stop.join(timeout=3.0)

            self.assertFalse(t_play.is_alive())
            self.assertFalse(t_stop.is_alive())
            self.assertEqual(errs, [])
            self.assertTrue(stop_done.is_set())
            self.assertEqual(api.out_max_concurrent_ops, 1)
            self.assertFalse(api.out_native_after_teardown)
            self.assertEqual(api.out_write_count, 0)
            self.assertEqual(api.out_unprepare_count, 1)
            self.assertEqual(api.out_close_count, 1)
            self.assertEqual(len(api.out_active_handles), 0)
            self.assertEqual(len(api.out_prepared_handles), 0)
            self.assertEqual(res[0].status, "interrupted")
            self.assertEqual(pb.state, PlaybackState.INTERRUPTED)

    def test_v7_02_stop_during_blocked_write(self):
        with scratch_temp_dir(prefix="v7_pb_") as d:
            wav_p = _make_wav(d)
            api = _V7InstrumentedWinmmAPI()
            api.write_release_ev = threading.Event()
            pb = AudioPlaybackService(winmm_api=api)
            pb._on_reset_waiting_ev = threading.Event()

            res, errs = [], []
            stop_done = threading.Event()
            def _run_play():
                try:
                    res.append(pb.play_wav(wav_p))
                except Exception as exc:
                    errs.append(exc)
            def _run_stop():
                try:
                    pb.stop_playback()
                except Exception as exc:
                    errs.append(exc)
                finally:
                    stop_done.set()

            t_play = threading.Thread(target=_run_play)
            t_stop = threading.Thread(target=_run_stop)
            try:
                t_play.start()
                self.assertTrue(api.write_entered_ev.wait(timeout=2.0))
                t_stop.start()
                # Prove stop_playback() actually entered _PlaybackSession.request_reset() before releasing write
                self.assertTrue(pb._on_reset_waiting_ev.wait(timeout=2.0))
                self.assertFalse(stop_done.is_set())
            finally:
                api.write_release_ev.set()
                t_play.join(timeout=3.0)
                t_stop.join(timeout=3.0)

            self.assertFalse(t_play.is_alive())
            self.assertFalse(t_stop.is_alive())
            self.assertEqual(errs, [])
            self.assertEqual(api.out_max_concurrent_ops, 1)
            self.assertFalse(api.out_native_after_teardown)
            self.assertEqual(api.out_reset_count, 1)
            self.assertEqual(api.out_unprepare_count, 1)
            self.assertEqual(api.out_close_count, 1)
            self.assertEqual(len(api.out_active_handles), 0)
            self.assertEqual(res[0].status, "interrupted")

    def test_v7_02_reset_while_active_and_multiple_simultaneous_stops(self):
        with scratch_temp_dir(prefix="v7_pb_") as d:
            wav_p = _make_wav(d)
            api = _V7InstrumentedWinmmAPI()
            pb = AudioPlaybackService(winmm_api=api)

            res = []
            t_play = threading.Thread(target=lambda: res.append(pb.play_wav(wav_p)))
            t_play.start()
            self.assertTrue(api.write_entered_ev.wait(timeout=2.0))

            bar = threading.Barrier(6)
            stops = [threading.Thread(target=lambda: (bar.wait(), pb.stop_playback())) for _ in range(6)]
            for s in stops:
                s.start()
            for s in stops:
                s.join(timeout=3.0)
            t_play.join(timeout=3.0)

            self.assertEqual(api.out_max_concurrent_ops, 1)
            self.assertFalse(api.out_native_after_teardown)
            self.assertEqual(api.out_reset_count, 1)
            self.assertEqual(api.out_unprepare_count, 1)
            self.assertEqual(api.out_close_count, 1)
            self.assertEqual(len(api.out_active_handles), 0)
            self.assertEqual(len(api.out_prepared_handles), 0)
            self.assertEqual(res[0].status, "interrupted")

    def test_v7_02_two_concurrent_play_wav_calls_no_overwrite(self):
        with scratch_temp_dir(prefix="v7_pb_") as d:
            wav_p = _make_wav(d)
            api = _V7InstrumentedWinmmAPI()
            api.write_release_ev = threading.Event()
            pb = AudioPlaybackService(winmm_api=api)

            r1, r2 = [], []
            t1 = threading.Thread(target=lambda: r1.append(pb.play_wav(wav_p)))
            t1.start()
            self.assertTrue(api.write_entered_ev.wait(timeout=2.0))

            # Second concurrent play_wav must be rejected as busy without opening a handle
            r2.append(pb.play_wav(wav_p))
            self.assertEqual(r2[0].status, "busy")
            self.assertEqual(api.out_open_count, 1)

            api.out_done_ev.set()
            api.write_release_ev.set()
            t1.join(timeout=3.0)
            self.assertEqual(r1[0].status, "played")
            self.assertEqual(pb.state, PlaybackState.IDLE)

    def test_v7_02_stop_versus_unprepare_and_close_teardown_barrier(self):
        with scratch_temp_dir(prefix="v7_pb_") as d:
            wav_p = _make_wav(d)
            # Stop vs Unprepare
            api = _V7InstrumentedWinmmAPI()
            api.out_done_ev.set()
            api.unprepare_release_ev = threading.Event()
            pb = AudioPlaybackService(winmm_api=api)
            res = []
            t_play = threading.Thread(target=lambda: res.append(pb.play_wav(wav_p)))
            t_play.start()
            self.assertTrue(api.unprepare_entered_ev.wait(timeout=2.0))
            pb.stop_playback()
            api.unprepare_release_ev.set()
            t_play.join(timeout=3.0)
            self.assertEqual(api.out_max_concurrent_ops, 1)
            self.assertFalse(api.out_native_after_teardown)
            self.assertEqual(api.out_reset_count, 0)

            # Stop vs Close
            api2 = _V7InstrumentedWinmmAPI()
            api2.out_done_ev.set()
            api2.close_release_ev = threading.Event()
            pb2 = AudioPlaybackService(winmm_api=api2)
            res2 = []
            t_play2 = threading.Thread(target=lambda: res2.append(pb2.play_wav(wav_p)))
            t_play2.start()
            self.assertTrue(api2.close_entered_ev.wait(timeout=2.0))
            pb2.stop_playback()
            api2.close_release_ev.set()
            t_play2.join(timeout=3.0)
            self.assertEqual(api2.out_max_concurrent_ops, 1)
            self.assertFalse(api2.out_native_after_teardown)
            self.assertEqual(api2.out_reset_count, 0)

    def test_v7_02_reset_unprepare_close_failures_poison_service(self):
        with scratch_temp_dir(prefix="v7_pb_") as d:
            wav_p = _make_wav(d)
            for field, rc in (("fail_out_reset_rc", 9), ("fail_out_unprepare_rc", 11), ("fail_out_close_rc", 6)):
                api = _V7InstrumentedWinmmAPI()
                setattr(api, field, rc)
                if field != "fail_out_reset_rc":
                    api.out_done_ev.set()
                pb = AudioPlaybackService(winmm_api=api)
                res = []
                t = threading.Thread(target=lambda: res.append(pb.play_wav(wav_p)))
                t.start()
                self.assertTrue(api.write_entered_ev.wait(timeout=2.0))
                if field == "fail_out_reset_rc":
                    pb.stop_playback()
                t.join(timeout=3.0)
                self.assertEqual(res[0].status, "error")
                self.assertEqual(pb.state, PlaybackState.ERROR)
                self.assertTrue(pb.is_poisoned)

                # Poisoned handle must remain unavailable for reuse
                opens_before = api.out_open_count
                r_next = pb.play_wav(wav_p)
                self.assertEqual(r_next.status, "error")
                self.assertEqual(api.out_open_count, opens_before)

    def test_v7_02_repeated_start_stop_cycles(self):
        with scratch_temp_dir(prefix="v7_pb_") as d:
            wav_p = _make_wav(d)
            api = _V7InstrumentedWinmmAPI()
            pb = AudioPlaybackService(winmm_api=api)
            for _ in range(10):
                api.write_entered_ev.clear()
                res = []
                t = threading.Thread(target=lambda: res.append(pb.play_wav(wav_p)))
                t.start()
                self.assertTrue(api.write_entered_ev.wait(timeout=2.0))
                pb.stop_playback()
                t.join(timeout=3.0)
                self.assertEqual(res[0].status, "interrupted")
            self.assertEqual(api.out_open_count, 10)
            self.assertEqual(api.out_close_count, 10)
            self.assertEqual(len(api.out_active_handles), 0)
            self.assertEqual(len(api.out_prepared_handles), 0)
            self.assertFalse(api.out_native_after_teardown)

    # --- V7-04: BiometricVault concurrent closure race test ---
    def test_v7_04_biometric_vault_concurrent_closure_rotation_revocation(self):
        with scratch_temp_dir(prefix="v7_vault_") as d:
            db_path = os.path.join(d, "vault.sqlite")
            key_path = os.path.join(d, "vault.dpapi")
            vault = BiometricVault(db_path, dek_path=key_path)
            vault.enroll("u_keep", [0.1] * 128, explicit_consent=True, modality="face")
            vault.enroll("u_rev", [0.2] * 128, explicit_consent=True, modality="face")

            bar = threading.Barrier(5)
            unexpected_errs: List[Exception] = []
            revoked_ok = {"done": False}

            def _enroll_worker():
                bar.wait()
                for i in range(6):
                    try:
                        vault.enroll(f"u_enr_{i}", [0.3] * 128, explicit_consent=True, modality="face")
                    except RuntimeError as exc:
                        if "closed" not in str(exc).lower():
                            unexpected_errs.append(exc)
                    except Exception as exc:
                        unexpected_errs.append(exc)

            def _rotate_worker():
                bar.wait()
                for _ in range(4):
                    try:
                        vault.rotate_key()
                    except RuntimeError as exc:
                        if "closed" not in str(exc).lower():
                            unexpected_errs.append(exc)
                    except Exception as exc:
                        unexpected_errs.append(exc)

            def _revoke_worker():
                bar.wait()
                try:
                    vault.revoke_and_delete("u_rev")
                    revoked_ok["done"] = True
                except RuntimeError as exc:
                    if "closed" not in str(exc).lower():
                        unexpected_errs.append(exc)
                except Exception as exc:
                    unexpected_errs.append(exc)

            def _read_worker():
                bar.wait()
                for _ in range(8):
                    try:
                        vault.get_all_active_templates("face")
                        vault.get_consent_record("u_keep")
                    except RuntimeError as exc:
                        if "closed" not in str(exc).lower():
                            unexpected_errs.append(exc)
                    except Exception as exc:
                        unexpected_errs.append(exc)

            def _close_worker():
                bar.wait()
                try:
                    vault.close()
                except Exception as exc:
                    unexpected_errs.append(exc)

            threads = [
                threading.Thread(target=fn)
                for fn in (_enroll_worker, _rotate_worker, _revoke_worker, _read_worker, _close_worker)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)

            self.assertEqual(unexpected_errs, [])
            with self.assertRaises(RuntimeError):
                vault.list_enrolled_user_ids()
            with self.assertRaises(RuntimeError):
                vault.enroll("u_post", [0.4] * 128, explicit_consent=True, modality="face")

            # Reopen preserves valid records & revocation state with consistent AAD
            v2 = BiometricVault(db_path, dek_path=key_path)
            faces = v2.get_all_active_templates("face")
            self.assertIn("u_keep", faces)
            if revoked_ok["done"]:
                self.assertNotIn("u_rev", faces)
            else:
                self.assertIn("u_rev", faces)
            v2.close()

    # --- V7-05: CameraService blocked Popen concurrent shutdown & bounded wait ---
    def test_v7_05_camera_blocked_popen_concurrent_shutdown_and_bounded_wait(self):
        popen_entered = threading.Event()
        popen_release = threading.Event()
        spawned: List[_V7FakeCameraProc] = []

        def _blocked_popen(*a, **kw):
            popen_entered.set()
            popen_release.wait(timeout=3.0)
            proc = _V7FakeCameraProc(pid=9301, ignore_stop=True)
            spawned.append(proc)
            return proc

        cam = CameraService(popen_factory=_blocked_popen)
        en_res = []
        t_en = threading.Thread(target=lambda: en_res.append(cam.enable_camera(True, owner_user_id="alice")))
        t_en.start()
        self.assertTrue(popen_entered.wait(timeout=2.0))

        sh_res = []
        t_sh = threading.Thread(target=lambda: sh_res.append(cam.immediate_shutdown(actor_user_id="alice", timeout_s=2.0)))
        t_sh.start()

        # While Popen is blocked, service must NOT report OFF
        self.assertNotEqual(cam.get_status().state, CameraState.OFF)

        popen_release.set()
        t_en.join(timeout=3.0)
        t_sh.join(timeout=3.0)

        self.assertEqual(len(spawned), 1)
        self.assertTrue(spawned[0].terminated or spawned[0].killed)
        self.assertEqual(cam.get_status().state, CameraState.OFF)

        # Restart works cleanly once unblocked
        cam._popen_factory = lambda *a, **kw: _V7FakeCameraProc(pid=9302)
        st_on = cam.enable_camera(True, owner_user_id="alice")
        self.assertEqual(st_on.state, CameraState.ACTIVE)
        self.assertEqual(cam.immediate_shutdown(actor_user_id="alice").state, CameraState.OFF)

        # Bounded shutdown behavior if Popen stays blocked past timeout_s
        popen_entered2 = threading.Event()
        popen_release2 = threading.Event()

        def _stuck_popen(*a, **kw):
            popen_entered2.set()
            popen_release2.wait(timeout=2.0)
            return _V7FakeCameraProc(pid=9303)

        cam_stuck = CameraService(popen_factory=_stuck_popen)
        t_en2 = threading.Thread(target=lambda: cam_stuck.enable_camera(True, owner_user_id="alice"))
        t_en2.start()
        self.assertTrue(popen_entered2.wait(timeout=2.0))
        st_bound = cam_stuck.immediate_shutdown(actor_user_id="alice", timeout_s=0.1)
        self.assertNotEqual(st_bound.state, CameraState.OFF)
        self.assertEqual(st_bound.state, CameraState.STOPPING)
        popen_release2.set()
        t_en2.join(timeout=3.0)

    # --- V7-06: _WinmmStreamHandle transactional initialization rollback ---
    def test_v7_06_winmm_stream_handle_alloc_failure_after_open_rolls_back(self):
        api = _V7InstrumentedWinmmAPI()
        hwi = ctypes.c_void_p(1001)
        api.in_active_handles = 1
        with self.assertRaises(ValueError):
            _WinmmStreamHandle(hwi, chunk_bytes=0, winmm_api=api)
        self.assertEqual(api.in_close_count, 1)
        self.assertEqual(api.in_unprepare_count, 0)
        self.assertEqual(api.in_active_handles, 0)

        # Partial prepare + close failure -> PoisonedBackendError & MicService stays reserved
        api2 = _V7InstrumentedWinmmAPI()
        api2.fail_in_prepare_on_call = 3
        api2.fail_in_close_rc = 7
        mic = MicrophoneCaptureService(backend=WinmmCaptureBackend(winmm_api=api2))
        with self.assertRaises(PoisonedBackendError):
            mic.enable_microphone(True, owner_user_id="alice")
        self.assertEqual(api2.in_unprepare_count, 2)
        self.assertEqual(api2.in_close_count, 1)
        st = mic.get_status()
        self.assertEqual(st.state, MicState.ERROR)
        self.assertTrue(st.backend_reserved)
        with self.assertRaises(RuntimeError):
            mic.enable_microphone(True, owner_user_id="alice")


if __name__ == "__main__":
    unittest.main()
