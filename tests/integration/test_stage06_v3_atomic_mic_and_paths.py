"""[V3 ADVERSARIAL CONCURRENCY & IMMUTABLE BOUNDARY] Stage 06 Security Tests."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
import unittest
from typing import List, Optional

from src.config.runtime_paths import (
    DEFAULT_CONFIG_PATH,
    IMMUTABLE_PROJECT_ROOT,
    TRUSTED_PROD_ROOT,
    RuntimePathError,
    RuntimePathsConfig,
    get_runtime_paths,
)
from src.vision.camera import CameraService
from src.voice.audio_io import AudioDeviceInfo, MicrophoneCaptureService, MicState


class _InstrumentedStream:
    def __init__(self, backend: "_InstrumentedBackend", fail_on_read: bool = False) -> None:
        self._backend = backend
        self._fail_on_read = fail_on_read
        self._closed = False

    def read_chunk(self, timeout_s: float) -> Optional[bytes]:
        if self._closed:
            return None
        if self._fail_on_read:
            raise OSError("Simulated USB microphone disconnect during capture")
        time.sleep(0.01)
        return b"\x01\x02" * 400

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            with self._backend.lock:
                self._backend.close_count += 1
                self._backend.active_streams = max(0, self._backend.active_streams - 1)


class _InstrumentedBackend:
    """[SIMULATED BACKEND] Barrier/event-instrumented fake capture backend for concurrency testing."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.open_count = 0
        self.close_count = 0
        self.active_streams = 0
        self.list_fail = False
        self.open_fail = False
        self.fail_on_read = False
        self.open_entered_ev = threading.Event()
        self.open_release_ev: Optional[threading.Event] = None

    def list_devices(self) -> List[AudioDeviceInfo]:
        if self.list_fail:
            raise RuntimeError("Simulated device enumeration failure")
        return [AudioDeviceInfo(device_id=0, name="Instrumented Fake Mic", channels=1)]

    def open_stream(self, device_id: int, sample_rate: int, channels: int) -> _InstrumentedStream:
        self.open_entered_ev.set()
        if self.open_release_ev is not None:
            self.open_release_ev.wait(timeout=5.0)
        if self.open_fail:
            raise RuntimeError("Simulated waveInOpen failure")
        with self.lock:
            self.open_count += 1
            self.active_streams += 1
        return _InstrumentedStream(self, fail_on_read=self.fail_on_read)


class TestStage06V3AtomicMicAndPaths(unittest.TestCase):
    # =========================================================================
    # FINDING A — ATOMIC MICROPHONE STARTUP & CONCURRENCY
    # =========================================================================
    def test_v3_simultaneous_same_user_enable_opens_single_stream(self):
        be = _InstrumentedBackend()
        be.open_release_ev = threading.Event()
        mic = MicrophoneCaptureService(backend=be)
        barrier = threading.Barrier(2)
        results, errors = [], []

        def _worker():
            barrier.wait()
            try:
                results.append(mic.enable_microphone(True, owner_user_id="alice", max_duration_s=5.0))
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_worker)
        t2 = threading.Thread(target=_worker)
        t1.start()
        t2.start()
        self.assertTrue(be.open_entered_ev.wait(timeout=2.0))
        time.sleep(0.05)
        be.open_release_ev.set()
        t1.join(timeout=3.0)
        t2.join(timeout=3.0)

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        self.assertEqual(be.open_count, 1)
        self.assertEqual(be.active_streams, 1)
        self.assertEqual(mic.get_status().state, MicState.ACTIVE)
        mic.immediate_shutdown(actor_user_id="alice")
        self.assertEqual(be.active_streams, 0)

    def test_v3_simultaneous_different_users_one_winner_one_denied(self):
        be = _InstrumentedBackend()
        be.open_release_ev = threading.Event()
        mic = MicrophoneCaptureService(backend=be)
        barrier = threading.Barrier(2)
        outcomes = {}

        def _worker(uid: str):
            barrier.wait()
            try:
                st = mic.enable_microphone(True, owner_user_id=uid, max_duration_s=5.0)
                outcomes[uid] = ("ok", st.owner_user_id)
            except PermissionError as exc:
                outcomes[uid] = ("denied", str(exc))

        t_a = threading.Thread(target=_worker, args=("alice",))
        t_b = threading.Thread(target=_worker, args=("bob",))
        t_a.start()
        t_b.start()
        self.assertTrue(be.open_entered_ev.wait(timeout=2.0))
        time.sleep(0.05)
        be.open_release_ev.set()
        t_a.join(timeout=3.0)
        t_b.join(timeout=3.0)

        ok_users = [u for u, (k, _) in outcomes.items() if k == "ok"]
        denied_users = [u for u, (k, _) in outcomes.items() if k == "denied"]
        self.assertEqual(len(ok_users), 1)
        self.assertEqual(len(denied_users), 1)
        self.assertEqual(be.open_count, 1)
        self.assertEqual(be.active_streams, 1)
        self.assertEqual(mic.get_status().owner_user_id, ok_users[0])
        mic.immediate_shutdown(actor_user_id=ok_users[0])
        self.assertEqual(be.active_streams, 0)

    def test_v3_shutdown_while_starting_cancels_cleanly_without_stream_leak(self):
        be = _InstrumentedBackend()
        be.open_release_ev = threading.Event()
        mic = MicrophoneCaptureService(backend=be)
        enable_res = []

        t_en = threading.Thread(target=lambda: enable_res.append(mic.enable_microphone(True, owner_user_id="alice")))
        t_en.start()
        self.assertTrue(be.open_entered_ev.wait(timeout=2.0))
        self.assertEqual(mic.get_status().state, MicState.STARTING)

        # Bob cannot stop Alice's STARTING capture
        with self.assertRaises(PermissionError):
            mic.immediate_shutdown(actor_user_id="bob")

        # Alice shuts down while open_stream is still blocked (V4: STOPPING until open returns)
        st_shut = mic.immediate_shutdown(actor_user_id="alice", timeout_s=0.05)
        self.assertEqual(st_shut.state, MicState.STOPPING)

        # Release blocked open_stream -> newly opened stream is closed immediately -> OFF
        be.open_release_ev.set()
        t_en.join(timeout=3.0)
        self.assertEqual(be.active_streams, 0)
        self.assertEqual(mic.get_status().state, MicState.OFF)

    def test_v3_startup_failures_release_reservation_and_recover(self):
        be = _InstrumentedBackend()
        mic = MicrophoneCaptureService(backend=be)

        # 1. Failure after reservation (list_devices raises)
        be.list_fail = True
        with self.assertRaises(RuntimeError):
            mic.enable_microphone(True, owner_user_id="alice")
        self.assertEqual(mic.get_status().state, MicState.ERROR)
        self.assertIsNone(mic.get_status().owner_user_id)

        # 2. Failure after stream open attempt (open_stream raises)
        be.list_fail = False
        be.open_fail = True
        with self.assertRaises(RuntimeError):
            mic.enable_microphone(True, owner_user_id="bob")
        self.assertEqual(mic.get_status().state, MicState.ERROR)
        self.assertEqual(be.active_streams, 0)

        # 3. Clean recovery on valid enable
        be.open_fail = False
        st = mic.enable_microphone(True, owner_user_id="bob")
        self.assertEqual(st.state, MicState.ACTIVE)
        mic.immediate_shutdown(actor_user_id="bob")
        self.assertEqual(be.active_streams, 0)

    def test_v3_worker_crash_and_stale_generation_isolation(self):
        be = _InstrumentedBackend()
        be.fail_on_read = True
        mic = MicrophoneCaptureService(backend=be)
        st1 = mic.enable_microphone(True, owner_user_id="alice")
        gen1 = st1.generation_id
        time.sleep(0.12)
        st_err = mic.get_status()
        self.assertEqual(st_err.state, MicState.ERROR)
        self.assertEqual(be.active_streams, 0)

        # Start newer generation for bob; stale gen1 cannot mutate gen2
        be.fail_on_read = False
        st2 = mic.enable_microphone(True, owner_user_id="bob")
        self.assertGreater(st2.generation_id, gen1)
        self.assertEqual(st2.state, MicState.ACTIVE)
        self.assertEqual(st2.owner_user_id, "bob")

        # Admin override shuts down bob cleanly
        st_adm = mic.immediate_shutdown(actor_user_id="adm", actor_is_admin=True)
        self.assertEqual(st_adm.state, MicState.OFF)
        self.assertEqual(be.active_streams, 0)

    def test_v3_camera_and_mic_ownership_remain_independent(self):
        be = _InstrumentedBackend()
        mic = MicrophoneCaptureService(backend=be)
        cam = CameraService()
        diag = cam.diagnose_cameras()
        if 0 not in diag.get("cameras", []):
            self.skipTest(f"REAL_HARDWARE_UNAVAILABLE: {diag}")
        try:
            cam.enable_camera(True, camera_index=0, owner_user_id="alice")
            mic.enable_microphone(True, owner_user_id="bob")
            self.assertEqual(cam.get_status().owner_user_id, "alice")
            self.assertEqual(mic.get_status().owner_user_id, "bob")
            # Alice cannot shut down Bob's mic; Bob cannot shut down Alice's camera
            with self.assertRaises(PermissionError):
                mic.immediate_shutdown(actor_user_id="alice")
            with self.assertRaises(PermissionError):
                cam.immediate_shutdown(actor_user_id="bob")
        finally:
            mic.immediate_shutdown(actor_is_admin=True)
            cam.immediate_shutdown(actor_is_admin=True)

    # =========================================================================
    # FINDING B — IMMUTABLE RUNTIME WORKSPACE BOUNDARY
    # =========================================================================
    def test_v3_runtime_paths_immutable_boundary_adversarial_suite(self):
        # 1. Legitimate production config passes
        rp = get_runtime_paths()
        self.assertEqual(rp.missing_resources(), [])
        self.assertEqual(os.path.normcase(rp.project_root), os.path.normcase(IMMUTABLE_PROJECT_ROOT))

        # 2. Config outside production workspace rejected
        with tempfile.TemporaryDirectory() as ext_tmp:
            ext_cfg = os.path.join(ext_tmp, "evil.json")
            with open(ext_cfg, "w", encoding="utf-8") as f:
                json.dump({"paths": {"a": "x"}}, f)
            with self.assertRaises(RuntimePathError):
                RuntimePathsConfig(config_path=ext_cfg)

            # Env override pointing outside prod workspace rejected
            old_env = os.environ.get("TL_AI_RUNTIME_PATHS_JSON")
            try:
                os.environ["TL_AI_RUNTIME_PATHS_JSON"] = ext_cfg
                get_runtime_paths.cache_clear()
                with self.assertRaises(RuntimePathError):
                    get_runtime_paths()
            finally:
                if old_env is None:
                    os.environ.pop("TL_AI_RUNTIME_PATHS_JSON", None)
                else:
                    os.environ["TL_AI_RUNTIME_PATHS_JSON"] = old_env
                get_runtime_paths.cache_clear()

        # 3. Test adversarial configs inside a temporary subdir of TRUSTED_PROD_ROOT
        with tempfile.TemporaryDirectory(dir=TRUSTED_PROD_ROOT, prefix="_v3_tmp_cfg_") as inner_tmp:
            def _load_cfg(obj) -> RuntimePathsConfig:
                p = os.path.join(inner_tmp, "test_cfg.json")
                with open(p, "w", encoding="utf-8") as f:
                    json.dump(obj, f)
                return RuntimePathsConfig(config_path=p)

            # Root override keys forbidden
            with self.assertRaises(RuntimePathError):
                _load_cfg({"project_root_relative_to_prod": "../../..", "paths": {"x": "../a"}})
            with self.assertRaises(RuntimePathError):
                _load_cfg({"project_root": "C:\\", "paths": {"x": "../a"}})

            # Empty/null, .. escape, absolute, drive, UNC, prefix confusion
            for bad_val in (
                "",
                None,
                "../../../Windows/System32/cmd.exe",
                r"A:\KAATYA TL BROS\TL AI SYSTEM\_stage03b\models\ggml-tiny.bin",
                r"D:\evil\payload.exe",
                r"\\attacker\share\model.onnx",
                r"../../../KAATYA TL BROS EVIL/payload.exe",
            ):
                with self.assertRaises(RuntimePathError):
                    _load_cfg({"paths": {"bad": bad_val}})

            # Malformed JSON fails closed
            bad_json = os.path.join(inner_tmp, "bad.json")
            with open(bad_json, "w", encoding="utf-8") as f:
                f.write("{broken json")
            with self.assertRaises(RuntimePathError):
                RuntimePathsConfig(config_path=bad_json)

            # Directory supplied as file & file supplied as directory rejected
            cfg_ok = _load_cfg({
                "paths": {
                    "is_dir": "../_stage03_remediation/models",
                    "is_file": "../_stage03e/models/silero_vad.onnx",
                    "missing": "../_stage03e/models/does_not_exist.onnx",
                },
                "directories": ["is_dir"],
            })
            with self.assertRaises(RuntimePathError):
                cfg_ok.require_file("is_dir")
            with self.assertRaises(RuntimePathError):
                cfg_ok.require_dir("is_file")
            with self.assertRaises(FileNotFoundError):
                cfg_ok.require_file("missing")

            # Junction/reparse-point escape inside prod root rejected
            junc_path = os.path.join(inner_tmp, "escape_junction")
            outside_target = os.environ.get("SystemRoot", r"C:\Windows")
            mk = subprocess.run(
                ["cmd", "/c", "mklink", "/J", junc_path, outside_target],
                capture_output=True,
                text=True,
            )
            if mk.returncode == 0 and os.path.lexists(junc_path):
                try:
                    rel_junc = os.path.relpath(os.path.join(junc_path, "win.ini"), TRUSTED_PROD_ROOT)
                    with self.assertRaises(RuntimePathError):
                        _load_cfg({"paths": {"junc": rel_junc}})
                finally:
                    subprocess.run(["cmd", "/c", "rmdir", junc_path], capture_output=True)


if __name__ == "__main__":
    unittest.main()
