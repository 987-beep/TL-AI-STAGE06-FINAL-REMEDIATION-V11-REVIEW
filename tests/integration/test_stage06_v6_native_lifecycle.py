"""[V6 PRODUCTION-CLASS NATIVE LIFECYCLE, BIOMETRIC, CAMERA & SCRATCH] Stage 06 Tests."""

from __future__ import annotations

import ctypes
import io
import os
import subprocess
import threading
import time
import unittest
import wave
from typing import Any, List, Optional

from src.config.runtime_paths import APPROVED_PROD_ROOT, RuntimePathError
from src.config.scratch import create_scratch_file, get_approved_scratch_dir, scratch_temp_dir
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
)


class _InstrumentedFakeWinmmAPI:
    """Injectable fake WinMM API driving the ACTUAL production _WinmmStreamHandle & AudioPlaybackService."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.in_open_count = 0
        self.in_prepare_count = 0
        self.in_add_count = 0
        self.in_start_count = 0
        self.in_stop_count = 0
        self.in_reset_count = 0
        self.in_unprepare_count = 0
        self.in_close_count = 0
        self.in_active_handles = 0
        self.prepared_ptrs: set[int] = set()
        self.teardown_started = False
        self.violation_after_teardown = False

        self.out_open_count = 0
        self.out_prepare_count = 0
        self.out_write_count = 0
        self.out_reset_count = 0
        self.out_unprepare_count = 0
        self.out_close_count = 0
        self.out_teardown_started = False
        self.out_reset_after_teardown = False

        # Failure injection controls
        self.fail_in_open_rc = 0
        self.fail_in_prepare_on_call = 0
        self.fail_in_add_on_call = 0
        self.fail_in_start_rc = 0
        self.fail_in_reset_rc = 0
        self.fail_in_unprepare_rc = 0
        self.fail_in_close_rc = 0
        self.fail_out_unprepare_rc = 0
        self.fail_out_close_rc = 0

        # Synchronization hooks
        self.mark_first_buf_done_on_start = False
        self.add_entered_ev = threading.Event()
        self.add_release_ev: Optional[threading.Event] = None
        self.close_entered_ev = threading.Event()
        self.close_release_ev: Optional[threading.Event] = None
        self.out_write_entered_ev = threading.Event()
        self.out_done_ev = threading.Event()

    def waveInGetNumDevs(self) -> int:
        return 1

    def waveInGetDevCapsW(self, dev_id: int, caps: Any, size: int) -> int:
        caps._obj.szPname = "Instrumented WinMM Mic"
        caps._obj.wChannels = 1
        return MMSYSERR_NOERROR

    def waveInOpen(self, phwi: Any, dev_id: int, pwfx: Any, cb: int, inst: int, flags: int) -> int:
        if self.fail_in_open_rc != 0:
            return self.fail_in_open_rc
        with self.lock:
            self.in_open_count += 1
            self.in_active_handles += 1
            phwi._obj.value = 1000 + self.in_open_count
            self.teardown_started = False
        return MMSYSERR_NOERROR

    def waveInPrepareHeader(self, hwi: Any, phdr: Any, size: int) -> int:
        with self.lock:
            self.in_prepare_count += 1
            if self.fail_in_prepare_on_call and self.in_prepare_count == self.fail_in_prepare_on_call:
                return 11
            self.prepared_ptrs.add(ctypes.addressof(phdr._obj))
        return MMSYSERR_NOERROR

    def waveInAddBuffer(self, hwi: Any, phdr: Any, size: int) -> int:
        with self.lock:
            if self.teardown_started:
                self.violation_after_teardown = True
            self.in_add_count += 1
            call_no = self.in_add_count
            if self.fail_in_add_on_call and call_no == self.fail_in_add_on_call:
                return 12
        if call_no > 4:
            self.add_entered_ev.set()
            if self.add_release_ev is not None:
                self.add_release_ev.wait(timeout=4.0)
        return MMSYSERR_NOERROR

    def waveInStart(self, hwi: Any) -> int:
        with self.lock:
            self.in_start_count += 1
            if self.fail_in_start_rc != 0:
                return self.fail_in_start_rc
        if self.mark_first_buf_done_on_start:
            # Caller can manually mark hdr.dwFlags |= WHDR_DONE on the handle
            pass
        return MMSYSERR_NOERROR

    def waveInStop(self, hwi: Any) -> int:
        with self.lock:
            self.teardown_started = True
            self.in_stop_count += 1
        return MMSYSERR_NOERROR

    def waveInReset(self, hwi: Any) -> int:
        with self.lock:
            self.teardown_started = True
            self.in_reset_count += 1
        return self.fail_in_reset_rc

    def waveInUnprepareHeader(self, hwi: Any, phdr: Any, size: int) -> int:
        with self.lock:
            self.teardown_started = True
            self.in_unprepare_count += 1
            self.prepared_ptrs.discard(ctypes.addressof(phdr._obj))
        return self.fail_in_unprepare_rc

    def waveInClose(self, hwi: Any) -> int:
        self.close_entered_ev.set()
        if self.close_release_ev is not None:
            self.close_release_ev.wait(timeout=4.0)
        with self.lock:
            self.in_close_count += 1
            self.in_active_handles = max(0, self.in_active_handles - 1)
        return self.fail_in_close_rc

    def waveOutGetNumDevs(self) -> int:
        return 1

    def waveOutGetDevCapsW(self, dev_id: int, caps: Any, size: int) -> int:
        caps._obj.szPname = "Instrumented WinMM Speaker"
        caps._obj.wChannels = 2
        return MMSYSERR_NOERROR

    def waveOutOpen(self, phwo: Any, dev_id: int, pwfx: Any, cb: int, inst: int, flags: int) -> int:
        with self.lock:
            self.out_open_count += 1
            phwo._obj.value = 2000 + self.out_open_count
            self.out_teardown_started = False
        return MMSYSERR_NOERROR

    def waveOutPrepareHeader(self, hwo: Any, phdr: Any, size: int) -> int:
        with self.lock:
            self.out_prepare_count += 1
        return MMSYSERR_NOERROR

    def waveOutWrite(self, hwo: Any, phdr: Any, size: int) -> int:
        with self.lock:
            self.out_write_count += 1
        self.out_write_entered_ev.set()

        def _finish():
            self.out_done_ev.wait(timeout=4.0)
            phdr._obj.dwFlags |= WHDR_DONE

        threading.Thread(target=_finish, daemon=True).start()
        return MMSYSERR_NOERROR

    def waveOutReset(self, hwo: Any) -> int:
        with self.lock:
            if self.out_teardown_started:
                self.out_reset_after_teardown = True
            self.out_reset_count += 1
        self.out_done_ev.set()
        return MMSYSERR_NOERROR

    def waveOutUnprepareHeader(self, hwo: Any, phdr: Any, size: int) -> int:
        with self.lock:
            self.out_teardown_started = True
            self.out_unprepare_count += 1
        return self.fail_out_unprepare_rc

    def waveOutClose(self, hwo: Any) -> int:
        with self.lock:
            self.out_teardown_started = True
            self.out_close_count += 1
        return self.fail_out_close_rc


class _FakeCameraProc:
    def __init__(self, pid: int = 9001, emit_ready: bool = True, exit_early: bool = False, ignore_stop: bool = False) -> None:
        self.pid = pid
        self._rc: Optional[int] = None
        self._ignore_stop = ignore_stop
        self.terminated = False
        self.killed = False
        self.stdin = io.StringIO()
        lines = []
        if emit_ready and not exit_early:
            lines.append(f'{{"event": "ready", "pid": {pid}, "width": 640, "height": 480}}\n')
        if exit_early:
            self._rc = 2
        self._stdout_lines = lines
        self._stop_ev = threading.Event()
        self.stdout = self._iter_stdout()
        self.stderr = iter([])

    def _iter_stdout(self):
        for l in self._stdout_lines:
            yield l
        if not self._rc:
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


class TestStage06V6NativeLifecycle(unittest.TestCase):
    # --- V6-01 & V6-07: Production _WinmmStreamHandle read/close interleaving ---
    def test_v6_01_production_winmm_handle_read_close_sync_and_8_callers(self):
        api = _InstrumentedFakeWinmmAPI()
        api.add_release_ev = threading.Event()
        be = WinmmCaptureBackend(winmm_api=api)
        handle = be.open_stream(0, 16000, 1)

        # Mark first header as done so read_chunk enters waveInAddBuffer and blocks on add_release_ev
        handle._headers[0].dwFlags |= WHDR_DONE
        handle._headers[0].dwBytesRecorded = 32
        read_res = []
        t_read = threading.Thread(target=lambda: read_res.append(handle.read_chunk(1.0)))
        t_read.start()
        self.assertTrue(api.add_entered_ev.wait(timeout=2.0))

        # 8 concurrent close() callers arrive while read_chunk is inside waveInAddBuffer
        bar = threading.Barrier(9)
        close_done = []
        close_threads = [
            threading.Thread(target=lambda: (bar.wait(), handle.close(), close_done.append(1)))
            for _ in range(8)
        ]
        for t in close_threads:
            t.start()

        bar.wait(timeout=2.0)
        # Teardown MUST NOT have started while read_chunk is in flight!
        self.assertEqual(api.in_stop_count, 0)
        self.assertEqual(api.in_unprepare_count, 0)
        self.assertEqual(api.in_close_count, 0)

        # Release read_chunk -> teardown executes exactly once
        api.add_release_ev.set()
        t_read.join(timeout=3.0)
        for t in close_threads:
            t.join(timeout=3.0)

        self.assertFalse(api.violation_after_teardown)
        self.assertEqual(len(close_done), 8)
        self.assertEqual(api.in_stop_count, 1)
        self.assertEqual(api.in_reset_count, 1)
        self.assertEqual(api.in_unprepare_count, 4)
        self.assertEqual(api.in_close_count, 1)
        self.assertEqual(api.in_active_handles, 0)

    def test_v6_01_native_reset_unprepare_close_failures_stay_fail_closed(self):
        for field in ("fail_in_reset_rc", "fail_in_unprepare_rc", "fail_in_close_rc"):
            api = _InstrumentedFakeWinmmAPI()
            setattr(api, field, 7)
            mic = MicrophoneCaptureService(backend=WinmmCaptureBackend(winmm_api=api))
            mic.enable_microphone(True, owner_user_id="alice")
            st = mic.immediate_shutdown(actor_user_id="alice")
            self.assertEqual(st.state, MicState.ERROR)
            self.assertTrue(st.backend_reserved)
            self.assertEqual(api.in_close_count, 1)
            with self.assertRaises(RuntimeError):
                mic.enable_microphone(True, owner_user_id="alice")

    # --- V6-02: Transactional WinMM initialization & rollback ---
    def test_v6_02_transactional_winmm_init_rollback_and_poisoned(self):
        # 1. Fail on 3rd prepare -> unprepare only 2 prepared headers + close once
        api1 = _InstrumentedFakeWinmmAPI()
        api1.fail_in_prepare_on_call = 3
        with self.assertRaises(RuntimeError):
            WinmmCaptureBackend(winmm_api=api1).open_stream(0, 16000, 1)
        self.assertEqual(api1.in_prepare_count, 3)
        self.assertEqual(api1.in_unprepare_count, 2)
        self.assertEqual(api1.in_close_count, 1)
        self.assertEqual(api1.in_active_handles, 0)

        # 2. Fail on 2nd addBuffer -> stop + reset + unprepare 4 + close
        api2 = _InstrumentedFakeWinmmAPI()
        api2.fail_in_add_on_call = 2
        with self.assertRaises(RuntimeError):
            WinmmCaptureBackend(winmm_api=api2).open_stream(0, 16000, 1)
        self.assertEqual(api2.in_stop_count, 1)
        self.assertEqual(api2.in_reset_count, 1)
        self.assertEqual(api2.in_unprepare_count, 4)
        self.assertEqual(api2.in_close_count, 1)

        # 3. Fail on start + rollback close fails -> PoisonedBackendError blocks future open
        api3 = _InstrumentedFakeWinmmAPI()
        api3.fail_in_start_rc = 5
        api3.fail_in_close_rc = 9
        mic = MicrophoneCaptureService(backend=WinmmCaptureBackend(winmm_api=api3))
        with self.assertRaises(PoisonedBackendError):
            mic.enable_microphone(True, owner_user_id="alice")
        self.assertEqual(mic.get_status().state, MicState.ERROR)
        self.assertTrue(mic.get_status().backend_reserved)
        with self.assertRaises(RuntimeError):
            mic.enable_microphone(True, owner_user_id="bob")

    # --- V6-03: BiometricVault concurrent enroll/revoke/read/close & rotation ---
    def test_v6_03_biometric_vault_concurrent_rotation_revocation_and_close(self):
        with scratch_temp_dir(prefix="v6_bio_") as d:
            db_p = os.path.join(d, "bio.sqlite")
            dek_p = os.path.join(d, "bio.dpapi")
            v = BiometricVault(db_p, dek_path=dek_p)
            v.enroll("u_keep", [0.33] * 128, explicit_consent=True, modality="face")
            v.enroll("u_rev", [0.66] * 128, explicit_consent=True, modality="face")

            errs = []
            bar = threading.Barrier(4)

            def _rot():
                bar.wait()
                try:
                    v.rotate_key()
                except Exception as exc:
                    errs.append(exc)

            def _enr():
                bar.wait()
                try:
                    v.enroll("u_new", [0.88] * 128, explicit_consent=True, modality="speaker")
                except Exception as exc:
                    errs.append(exc)

            def _rev():
                bar.wait()
                try:
                    v.revoke_and_delete("u_rev", modality="face")
                except Exception as exc:
                    errs.append(exc)

            def _rd():
                bar.wait()
                try:
                    _ = v.get_all_active_templates(modality="face")
                except Exception as exc:
                    errs.append(exc)

            ts = [threading.Thread(target=fn) for fn in (_rot, _enr, _rev, _rd)]
            for t in ts:
                t.start()
            for t in ts:
                t.join(timeout=15.0)
            self.assertEqual(errs, [])
            v.close()

            # Closed vault rejects access cleanly
            with self.assertRaises(RuntimeError):
                v.list_enrolled_user_ids("face")

            # Restart verifies all active records decrypt and revoked stays revoked
            v2 = BiometricVault(db_p, dek_path=dek_p)
            faces = v2.get_all_active_templates("face")
            spks = v2.get_all_active_templates("speaker")
            self.assertIn("u_keep", faces)
            self.assertNotIn("u_rev", faces)
            self.assertIn("u_new", spks)
            v2.close()

    # --- V6-04: AudioPlaybackService handle sync & error state ---
    def test_v6_04_playback_handle_sync_and_close_error(self):
        with scratch_temp_dir(prefix="v6_pb_") as d:
            wav_p = os.path.join(d, "tone.wav")
            with wave.open(wav_p, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * 1600)

            api = _InstrumentedFakeWinmmAPI()
            pb = AudioPlaybackService(winmm_api=api)
            res = []
            t = threading.Thread(target=lambda: res.append(pb.play_wav(wav_p)))
            t.start()
            self.assertTrue(api.out_write_entered_ev.wait(timeout=2.0))
            self.assertTrue(pb.stop_playback())
            t.join(timeout=3.0)
            self.assertFalse(api.out_reset_after_teardown)
            self.assertEqual(api.out_unprepare_count, 1)
            self.assertEqual(api.out_close_count, 1)
            self.assertEqual(res[0].status, "interrupted")

            # Unprepare/close failure transitions to ERROR (not false IDLE)
            api2 = _InstrumentedFakeWinmmAPI()
            api2.fail_out_close_rc = 6
            api2.out_done_ev.set()
            pb2 = AudioPlaybackService(winmm_api=api2)
            r2 = pb2.play_wav(wav_p)
            self.assertEqual(r2.status, "error")
            self.assertEqual(pb2.state, PlaybackState.ERROR)

    # --- V6-05: Approved scratch workspace confinement ---
    def test_v6_05_scratch_files_confined_to_approved_prod_root(self):
        sdir = get_approved_scratch_dir()
        self.assertTrue(os.path.normcase(sdir).startswith(os.path.normcase(APPROVED_PROD_ROOT)))
        f = create_scratch_file(suffix=".wav", prefix="v6_test_")
        try:
            self.assertTrue(os.path.normcase(f).startswith(os.path.normcase(sdir)))
            self.assertTrue(os.path.isfile(f))
        finally:
            if os.path.exists(f):
                os.remove(f)
        with self.assertRaises(RuntimePathError):
            get_approved_scratch_dir(r"C:\Windows\Temp")

    # --- V6-06: CameraService atomic STARTING, Popen failure & race tests ---
    def test_v6_06_camera_popen_failure_race_and_ignore_stop(self):
        # 1. Popen raises -> rolls back STARTING to ERROR, then recovers
        def _boom(*a, **kw):
            raise OSError("Simulated Popen failure")

        cam1 = CameraService(popen_factory=_boom)
        with self.assertRaises(OSError):
            cam1.enable_camera(True, owner_user_id="alice")
        self.assertEqual(cam1.get_status().state, CameraState.ERROR)

        # 2. Worker exits before ready -> ERROR
        cam2 = CameraService(popen_factory=lambda *a, **kw: _FakeCameraProc(exit_early=True))
        st2 = cam2.enable_camera(True, owner_user_id="alice", startup_timeout_s=2.0)
        self.assertEqual(st2.state, CameraState.ERROR)

        # 3. Two simultaneous enable_camera() -> single Popen
        popen_cnt = {"n": 0}
        popen_entered = threading.Event()
        gate = threading.Event()

        def _gated_popen(*a, **kw):
            popen_cnt["n"] += 1
            popen_entered.set()
            gate.wait(timeout=3.0)
            return _FakeCameraProc(pid=9100 + popen_cnt["n"], ignore_stop=True)

        cam3 = CameraService(popen_factory=_gated_popen)
        bar = threading.Barrier(2)
        res3 = []
        t1 = threading.Thread(target=lambda: (bar.wait(), res3.append(cam3.enable_camera(True, owner_user_id="alice"))))
        t2 = threading.Thread(target=lambda: (bar.wait(), res3.append(cam3.enable_camera(True, owner_user_id="alice"))))
        t1.start()
        t2.start()
        self.assertTrue(popen_entered.wait(timeout=2.0))
        gate.set()
        t1.join(timeout=3.0)
        t2.join(timeout=3.0)
        self.assertEqual(popen_cnt["n"], 1)
        self.assertEqual(cam3.get_status().state, CameraState.ACTIVE)

        # Worker ignores STOP -> terminate() kills it cleanly on immediate_shutdown
        st_off = cam3.immediate_shutdown(actor_user_id="alice")
        self.assertEqual(st_off.state, CameraState.OFF)


if __name__ == "__main__":
    unittest.main()
