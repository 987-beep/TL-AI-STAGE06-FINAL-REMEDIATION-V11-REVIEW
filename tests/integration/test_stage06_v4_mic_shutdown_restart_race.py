"""[V4 ADVERSARIAL CONCURRENCY & INSTALLATION-ROOT ANCHOR] Stage 06 Security Tests."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from typing import List, Optional

from src.config.runtime_paths import (
    APPROVED_PROD_ROOT,
    APPROVED_PROJECT_ROOT,
    RuntimePathError,
    RuntimePathsConfig,
    get_runtime_paths,
)
from src.vision.camera import CameraService
from src.voice.audio_io import AudioDeviceInfo, MicrophoneCaptureService, MicState


class _V4InstrumentedStream:
    def __init__(self, backend: "_V4InstrumentedBackend", fail_on_read: bool = False, fail_on_close: bool = False) -> None:
        self._be = backend
        self._fail_on_read = fail_on_read
        self._fail_on_close = fail_on_close
        self._closed = False

    def read_chunk(self, timeout_s: float) -> Optional[bytes]:
        if self._closed:
            return None
        if self._fail_on_read:
            raise OSError("Simulated worker crash/read error during active capture")
        time.sleep(0.01)
        return b"\x01\x02" * 320

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with self._be.lock:
            self._be.close_count += 1
            self._be.active_streams = max(0, self._be.active_streams - 1)
        if self._fail_on_close:
            raise RuntimeError("Simulated stream.close() failure")


class _V4InstrumentedBackend:
    """[SIMULATED BACKEND] Tracks exact concurrent open_stream() and active_streams peaks."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.open_count = 0
        self.close_count = 0
        self.concurrent_opens = 0
        self.max_concurrent_open_operations = 0
        self.active_streams = 0
        self.max_active_streams = 0
        self.open_fail = False
        self.fail_on_read = False
        self.fail_on_close = False
        self.open_entered_ev = threading.Event()
        self.open_release_ev: Optional[threading.Event] = None

    def list_devices(self) -> List[AudioDeviceInfo]:
        return [AudioDeviceInfo(device_id=0, name="V4 Instrumented Fake Mic", channels=1)]

    def open_stream(self, device_id: int, sample_rate: int, channels: int) -> _V4InstrumentedStream:
        with self.lock:
            self.concurrent_opens += 1
            self.max_concurrent_open_operations = max(self.max_concurrent_open_operations, self.concurrent_opens)
        try:
            self.open_entered_ev.set()
            if self.open_release_ev is not None:
                self.open_release_ev.wait(timeout=5.0)
            if self.open_fail:
                raise RuntimeError("Simulated open_stream failure")
            with self.lock:
                self.open_count += 1
                self.active_streams += 1
                self.max_active_streams = max(self.max_active_streams, self.active_streams)
            return _V4InstrumentedStream(self, fail_on_read=self.fail_on_read, fail_on_close=self.fail_on_close)
        finally:
            with self.lock:
                self.concurrent_opens -= 1


class TestStage06V4MicShutdownRestartRace(unittest.TestCase):
    # =========================================================================
    # FINDING A — MICROPHONE SHUTDOWN / STARTUP RACE INVARIANTS (A..L)
    # =========================================================================
    def test_v4_scenario_a_proper_event_sync_alice_shutdown_then_bob_starts(self):
        be = _V4InstrumentedBackend()
        gate_ev = threading.Event()
        be.open_release_ev = gate_ev
        mic = MicrophoneCaptureService(backend=be)

        alice_res = []
        t_alice = threading.Thread(target=lambda: alice_res.append(mic.enable_microphone(True, owner_user_id="alice")))
        t_alice.start()
        self.assertTrue(be.open_entered_ev.wait(timeout=2.0))

        # Alice requests shutdown with short wait -> remains STOPPING + backend_reserved=True
        st_shut = mic.immediate_shutdown(actor_user_id="alice", timeout_s=0.05)
        self.assertEqual(st_shut.state, MicState.STOPPING)
        self.assertTrue(st_shut.backend_reserved)

        # Bob tries to start while Alice's open_stream is still blocked
        bob_res, bob_err = [], []
        t_bob = threading.Thread(
            target=lambda: bob_res.append(mic.enable_microphone(True, owner_user_id="bob", wait_timeout_s=4.0))
        )
        t_bob.start()
        time.sleep(0.08)
        self.assertEqual(be.max_concurrent_open_operations, 1)
        self.assertEqual(be.open_count, 0)

        # Unblock Alice's open_stream -> Alice's returned stream is immediately closed, THEN Bob opens
        be.open_release_ev = None
        gate_ev.set()
        t_alice.join(timeout=3.0)
        t_bob.join(timeout=3.0)

        self.assertEqual(be.max_concurrent_open_operations, 1)
        self.assertEqual(be.max_active_streams, 1)
        self.assertEqual(be.open_count, 2)
        self.assertEqual(len(bob_res), 1)
        self.assertEqual(bob_res[0].state, MicState.ACTIVE)
        self.assertEqual(bob_res[0].owner_user_id, "bob")

        mic.immediate_shutdown(actor_user_id="bob")
        self.assertEqual(be.active_streams, 0)

    def test_v4_scenarios_d_e_f_g_shutdown_races_and_simultaneous_shutdown(self):
        # D & F: Shutdown races with successful open + multiple simultaneous shutdowns
        be = _V4InstrumentedBackend()
        gate_ev = threading.Event()
        be.open_release_ev = gate_ev
        mic = MicrophoneCaptureService(backend=be)

        t_en = threading.Thread(target=lambda: mic.enable_microphone(True, owner_user_id="alice"))
        t_en.start()
        self.assertTrue(be.open_entered_ev.wait(timeout=2.0))

        shut_results = []
        bar = threading.Barrier(2)

        def _shut():
            bar.wait()
            shut_results.append(mic.immediate_shutdown(actor_user_id="alice", timeout_s=3.0))

        ts1 = threading.Thread(target=_shut)
        ts2 = threading.Thread(target=_shut)
        ts1.start()
        ts2.start()
        time.sleep(0.05)
        gate_ev.set()
        t_en.join(timeout=3.0)
        ts1.join(timeout=3.0)
        ts2.join(timeout=3.0)

        self.assertEqual(be.active_streams, 0)
        self.assertEqual(mic.get_status().state, MicState.OFF)
        self.assertFalse(mic.get_status().backend_reserved)

        # E & G: Shutdown races with failed open -> ERROR -> clean recovery
        be2 = _V4InstrumentedBackend()
        gate2 = threading.Event()
        be2.open_release_ev = gate2
        be2.open_fail = True
        mic2 = MicrophoneCaptureService(backend=be2)
        en_errs = []

        def _en_fail():
            try:
                mic2.enable_microphone(True, owner_user_id="alice")
            except RuntimeError as exc:
                en_errs.append(exc)

        t_ef = threading.Thread(target=_en_fail)
        t_ef.start()
        self.assertTrue(be2.open_entered_ev.wait(timeout=2.0))
        t_sh = threading.Thread(target=lambda: mic2.immediate_shutdown(actor_user_id="alice", timeout_s=3.0))
        t_sh.start()
        time.sleep(0.05)
        gate2.set()
        t_ef.join(timeout=3.0)
        t_sh.join(timeout=3.0)

        self.assertEqual(len(en_errs), 1)
        self.assertFalse(mic2.get_status().backend_reserved)
        # Recovery works cleanly
        be2.open_fail = False
        be2.open_release_ev = None
        st_rec = mic2.enable_microphone(True, owner_user_id="bob")
        self.assertEqual(st_rec.state, MicState.ACTIVE)
        mic2.immediate_shutdown(actor_user_id="bob")
        self.assertEqual(be2.active_streams, 0)

    def test_v4_scenario_i_j_close_exception_and_worker_crash(self):
        # I: stream.close() raises exception -> ERROR recorded, never false OFF
        be = _V4InstrumentedBackend()
        be.fail_on_close = True
        mic = MicrophoneCaptureService(backend=be)
        mic.enable_microphone(True, owner_user_id="alice")
        st_err = mic.immediate_shutdown(actor_user_id="alice")
        self.assertEqual(st_err.state, MicState.ERROR)
        self.assertIn("Stream close failed", st_err.last_error or "")
        self.assertEqual(be.active_streams, 0)

        # J: worker crashes during active capture -> ERROR, no orphan thread/stream
        be2 = _V4InstrumentedBackend()
        be2.fail_on_read = True
        mic2 = MicrophoneCaptureService(backend=be2)
        mic2.enable_microphone(True, owner_user_id="alice")
        time.sleep(0.1)
        st2 = mic2.get_status()
        self.assertEqual(st2.state, MicState.ERROR)
        self.assertEqual(be2.active_streams, 0)
        mic2.immediate_shutdown(actor_is_admin=True)
        self.assertEqual(be2.active_streams, 0)

    def test_v4_scenario_k_l_simultaneous_same_and_diff_users_plus_camera_isolation(self):
        be = _V4InstrumentedBackend()
        gate = threading.Event()
        be.open_release_ev = gate
        mic = MicrophoneCaptureService(backend=be)
        bar = threading.Barrier(2)
        res, errs = [], []

        def _same():
            bar.wait()
            try:
                res.append(mic.enable_microphone(True, owner_user_id="alice"))
            except Exception as exc:
                errs.append(exc)

        t1 = threading.Thread(target=_same)
        t2 = threading.Thread(target=_same)
        t1.start()
        t2.start()
        self.assertTrue(be.open_entered_ev.wait(timeout=2.0))
        time.sleep(0.05)
        gate.set()
        t1.join(timeout=3.0)
        t2.join(timeout=3.0)

        self.assertEqual(errs, [])
        self.assertEqual(be.max_concurrent_open_operations, 1)
        self.assertEqual(be.max_active_streams, 1)
        self.assertEqual(be.open_count, 1)

        cam = CameraService()
        if 0 in cam.discover_cameras():
            cam.enable_camera(True, camera_index=0, owner_user_id="bob")
            self.assertEqual(cam.get_status().owner_user_id, "bob")
            self.assertEqual(mic.get_status().owner_user_id, "alice")
            cam.immediate_shutdown(actor_user_id="bob")
        mic.immediate_shutdown(actor_user_id="alice")
        self.assertEqual(be.active_streams, 0)

    # =========================================================================
    # FINDING B — CODE-ANCHORED APPROVED INSTALLATION-ROOT BOUNDARY
    # =========================================================================
    def test_v4_installation_root_relocation_and_fake_marker_rejected(self):
        rp = get_runtime_paths()
        self.assertEqual(os.path.normcase(rp.prod_root), os.path.normcase(APPROVED_PROD_ROOT))
        self.assertEqual(os.path.normcase(rp.project_root), os.path.normcase(APPROVED_PROJECT_ROOT))
        self.assertEqual(rp.missing_resources(), [])

        # Simulate source tree copied to another directory, another drive, or prefix-confused sibling
        for relocated_module in (
            r"A:\OTHER_DIR\TL_AI_PRODUCTION\src\config\runtime_paths.py",
            r"D:\COPIED\TL AI SYSTEM\TL_AI_PRODUCTION\src\config\runtime_paths.py",
            r"A:\KAATYA TL BROS EVIL\TL AI SYSTEM\TL_AI_PRODUCTION\src\config\runtime_paths.py",
        ):
            with self.assertRaises(RuntimePathError):
                RuntimePathsConfig(_module_file_for_anchor_check=relocated_module)

        # Passing an unapproved prod_root is rejected
        with self.assertRaises(RuntimePathError):
            RuntimePathsConfig(prod_root=r"A:\KAATYA TL BROS EVIL\TL AI SYSTEM\TL_AI_PRODUCTION")

        # Attacker creating a fake config/marker in an unapproved directory cannot establish trust
        with tempfile.TemporaryDirectory() as evil_dir:
            fake_cfg = os.path.join(evil_dir, "runtime_paths.json")
            with open(fake_cfg, "w", encoding="utf-8") as f:
                json.dump({"paths": {"voice_python": "../_stage03_remediation/python_env/Scripts/python.exe"}}, f)
            with self.assertRaises(RuntimePathError):
                RuntimePathsConfig(config_path=fake_cfg, prod_root=evil_dir)


if __name__ == "__main__":
    unittest.main()
