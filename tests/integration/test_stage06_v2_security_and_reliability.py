"""[ADVERSARIAL, FAILURE-INJECTION & CONCURRENCY] Stage 06 V2 Security & Reliability Tests."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
import wave
from fastapi.testclient import TestClient

from src.brain.central_brain import CentralBrain
from src.brain.model_registry import ModelRegistry
from src.brain.multimodal import MultimodalContextService, MultimodalObservation
from src.brain.personality import PersonalityProfile
from src.brain.resource_guard import ResourceGuard
from src.config.runtime_paths import RuntimePathError, RuntimePathsConfig, get_runtime_paths
from src.interface.api import create_app
from src.interface.auth import SessionManager
from src.memory.memory_store import MemoryStore
from src.vision.biometric_vault import BiometricVault
from src.vision.camera import CameraService, CameraState
from src.vision.pipeline import FaceObservation, VisionFrameResult
from src.voice.audio_io import AudioDeviceInfo, MicrophoneCaptureService, MicState
from src.voice.speaker import SpeakerMatchResult
from src.voice.turn_manager import VoiceService
from src.voice.vad import VoiceActivityService

PROD_ROOT = r"A:\KAATYA TL BROS\TL AI SYSTEM\TL_AI_PRODUCTION"
WAV_EN = r"A:\KAATYA TL BROS\TL AI SYSTEM\_stage03e\audio\en_cmd_heart_16k.wav"


class _SimulatedStreamHandle:
    def __init__(self, pcm_bytes: bytes) -> None:
        self._pcm = pcm_bytes
        self._pos = 0
        self._closed = False

    def read_chunk(self, timeout_s: float) -> bytes | None:
        if self._closed:
            return None
        if self._pos >= len(self._pcm):
            time.sleep(0.02)
            return None
        chunk = self._pcm[self._pos : self._pos + 3200]
        self._pos += 3200
        return chunk

    def close(self) -> None:
        self._closed = True


class _SimulatedCaptureBackend:
    """[SIMULATED BACKEND] In-memory PCM backend for ownership, overflow & PCM-to-turn tests."""

    def __init__(self, pcm_bytes: bytes) -> None:
        self.pcm_bytes = pcm_bytes
        self.open_count = 0

    def list_devices(self):
        return [AudioDeviceInfo(device_id=0, name="Simulated Mic (Test Only)", channels=1)]

    def open_stream(self, device_id: int, sample_rate: int, channels: int):
        self.open_count += 1
        return _SimulatedStreamHandle(self.pcm_bytes)


class TestStage06V2SecurityAndReliability(unittest.TestCase):
    def setUp(self) -> None:
        ResourceGuard.reset_for_tests(force=True)
        self.tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()
        ResourceGuard.reset_for_tests(force=True)

    def _setup_api(self, mic_backend=None):
        mem = MemoryStore(":memory:")
        reg = ModelRegistry.from_json(os.path.join(PROD_ROOT, "model_registry", "selected_models.json"))
        pers = PersonalityProfile.from_json(os.path.join(PROD_ROOT, "config", "personality_profile.json"))
        guard = ResourceGuard()
        brain = CentralBrain(reg, guard, mem, personality=pers)
        auth = SessionManager(auth_db_path=os.path.join(self.tmpdir.name, "v2_auth.sqlite"))
        vault = BiometricVault(
            os.path.join(self.tmpdir.name, "v2_bio.sqlite"),
            dek_path=os.path.join(self.tmpdir.name, "v2_bio.dpapi"),
        )
        vs = VoiceService(brain, mic_backend=mic_backend)
        cam = CameraService()
        app = create_app(brain, session_manager=auth, production_mode=False, camera_service=cam, voice_service=vs, biometric_vault=vault)
        client = TestClient(app)

        boot = auth.read_local_bootstrap_secret_for_desktop()
        adm_tok = client.post("/api/v1/auth/admin/enroll", json={"admin_id": "adm_v2", "admin_password": "AdminV2Password!99", "bootstrap_secret": boot}).json()["access_token"]
        inv_a = client.post("/api/v1/auth/admin/invitations", headers={"Authorization": f"Bearer {adm_tok}"}, json={"user_id": "alice"}).json()["invitation_token"]
        inv_b = client.post("/api/v1/auth/admin/invitations", headers={"Authorization": f"Bearer {adm_tok}"}, json={"user_id": "bob"}).json()["invitation_token"]
        tok_a = client.post("/api/v1/auth/register", json={"user_id": "alice", "password": "AliceV2Password!99", "invitation_token": inv_a}).json()["access_token"]
        tok_b = client.post("/api/v1/auth/register", json={"user_id": "bob", "password": "BobV2Password!99", "invitation_token": inv_b}).json()["access_token"]
        return client, brain, mem, auth, vault, vs, cam, {"Authorization": f"Bearer {adm_tok}"}, {"Authorization": f"Bearer {tok_a}"}, {"Authorization": f"Bearer {tok_b}"}

    # --- Finding A: Untrusted multimodal identity injection ---
    def test_finding_a_rejects_untrusted_multimodal_identity_injection(self):
        client, brain, mem, auth, vault, vs, cam, hdr_adm, hdr_a, hdr_b = self._setup_api()
        try:
            # 1. API rejects client-forged recognized_user_id, speaker_estimate, vision_summary
            for bad_payload in (
                {"conversation_id": "c1", "text_input": "hi", "recognized_user_id": "bob"},
                {"conversation_id": "c1", "text_input": "hi", "speaker_estimate": {"speaker_id": "bob", "status": "matched", "similarity": 0.99}},
                {"conversation_id": "c1", "text_input": "hi", "vision_summary": {"faces": [{"track_id": "t1", "identity_status": "matched", "recognized_user_id": "bob"}]}},
            ):
                r = client.post("/api/v1/multimodal/observe", headers=hdr_a, json=bad_payload)
                self.assertEqual(r.status_code, 422)

            # 2. Direct service call with trusted_server_origin=False rejects vision_frame & speaker_estimate
            mm = MultimodalContextService(brain)
            forged_vis = VisionFrameResult(False, 120.0, 1, [FaceObservation("t1", (0, 0, 10, 10), 0.9, True, "matched", "bob", 0.95, 478, {"bad_cue": 99.0})], 10.0, 100.0)
            with self.assertRaises(PermissionError):
                mm.process_observation(MultimodalObservation("alice", "c1", text_input="who is here?", vision_frame=forged_vis, trusted_server_origin=False))

            forged_spk = SpeakerMatchResult("bob", "matched", 0.99, False, 10.0, 50.0)
            with self.assertRaises(PermissionError):
                mm.process_observation(MultimodalObservation("alice", "c1", text_input="who spoke?", speaker_estimate=forged_spk, trusted_server_origin=False))

            # 3. Unverified user claim is explicitly labeled untrusted, never camera recognition
            ctx, _ = mm.build_privacy_filtered_context(
                MultimodalObservation("alice", "c1", text_input="hi", unverified_user_claim="Bob is standing here")
            )
            self.assertIn("unverified_user_claim(not_camera_or_speaker_recognition=", ctx)
            self.assertNotIn("consented_recognized_users", ctx)
        finally:
            vault.close()
            auth.close()
            mem.close()

    # --- Finding B: Microphone ownership, concurrency, overflow & PCM-to-turn ---
    def test_finding_b_mic_ownership_concurrency_overflow_and_simulated_pcm_turn(self):
        with wave.open(WAV_EN, "rb") as wf:
            pcm_en = wf.readframes(wf.getnframes())
        backend = _SimulatedCaptureBackend(pcm_en)
        client, brain, mem, auth, vault, vs, cam, hdr_adm, hdr_a, hdr_b = self._setup_api(mic_backend=backend)
        try:
            # User A enables mic
            r_on = client.post("/api/v1/voice/mic/enable", headers=hdr_a, json={"explicit_user_enable": True, "max_duration_s": 5.0})
            self.assertEqual(r_on.status_code, 200)
            self.assertTrue(r_on.json()["active"])

            # Concurrent repeat enable by User A is idempotent (no second stream)
            r_rep = client.post("/api/v1/voice/mic/enable", headers=hdr_a, json={"explicit_user_enable": True, "max_duration_s": 5.0})
            self.assertEqual(r_rep.status_code, 200)
            self.assertEqual(backend.open_count, 1)

            # User B cannot replace, drain, stop mic, or shut down voice globally
            self.assertEqual(client.post("/api/v1/voice/mic/enable", headers=hdr_b, json={"explicit_user_enable": True}).status_code, 403)
            self.assertEqual(client.post("/api/v1/voice/mic/shutdown", headers=hdr_b).status_code, 403)
            self.assertEqual(client.post("/api/v1/voice/shutdown", headers=hdr_b).status_code, 403)
            with self.assertRaises(PermissionError):
                vs.mic.drain_pcm(actor_user_id="bob")

            # Wait briefly for simulated chunks to buffer, then run complete PCM-to-conversation turn
            time.sleep(0.25)
            turn = vs.capture_and_process_turn(user_id="alice", conversation_id="c_pcm", synthesize_reply=False, available_override_gib=4.30)
            self.assertTrue(turn.vad.speech_detected)
            self.assertIsNotNone(turn.stt)
            self.assertIn("weather", turn.stt.text.lower())

            # User A shuts down mic cleanly
            r_off = client.post("/api/v1/voice/mic/shutdown", headers=hdr_a)
            self.assertEqual(r_off.status_code, 200)
            self.assertFalse(r_off.json()["active"])

            # Admin override can shut down User A's active mic
            self.assertEqual(client.post("/api/v1/voice/mic/enable", headers=hdr_a, json={"explicit_user_enable": True}).status_code, 200)
            self.assertEqual(client.post("/api/v1/voice/mic/shutdown", headers=hdr_adm).status_code, 200)

            # Bounded overflow tracking test
            mic_small = MicrophoneCaptureService(backend=_SimulatedCaptureBackend(b"\x01\x02" * 20000), max_chunks=5, max_bytes=6400)
            mic_small.enable_microphone(True, owner_user_id="alice", max_duration_s=1.0)
            time.sleep(0.25)
            st_ov = mic_small.get_status()
            mic_small.immediate_shutdown(actor_user_id="alice")
            self.assertGreater(st_ov.overflow_chunks, 0)
            self.assertGreater(st_ov.overflow_bytes, 0)
        finally:
            vs.shutdown()
            vault.close()
            auth.close()
            mem.close()

    # --- Finding C: Crash-safe biometric key rotation failure injection ---
    def test_finding_c_key_rotation_crash_recovery_all_boundaries(self):
        phases = [
            "before_staging",
            "during_staging",
            "during_reencrypt",
            "before_db_commit",
            "after_db_commit",
            "during_promote",
        ]
        for idx, phase in enumerate(phases):
            db_p = os.path.join(self.tmpdir.name, f"rot_{idx}.sqlite")
            dek_p = os.path.join(self.tmpdir.name, f"rot_{idx}.dpapi")
            v = BiometricVault(db_p, dek_path=dek_p)
            v.enroll("alice", [0.42] * 128, explicit_consent=True, modality="face", actor_user_id="alice")
            v.enroll("alice", [0.77] * 256, explicit_consent=True, modality="speaker", actor_user_id="alice")

            def _boom(p: str, target=phase) -> None:
                if p == target:
                    raise RuntimeError(f"Simulated crash at {p}")

            with self.assertRaises(RuntimeError):
                v.rotate_key(_test_fail_hook=_boom)
            v.close()

            # Restart & recover automatically
            v_rec = BiometricVault(db_p, dek_path=dek_p)
            faces = v_rec.get_all_active_templates(modality="face")
            spks = v_rec.get_all_active_templates(modality="speaker")
            self.assertAlmostEqual(faces["alice"][0], 0.42, places=5)
            self.assertAlmostEqual(spks["alice"][0], 0.77, places=5)
            v_rec.close()

        # Tampered key file must fail closed
        db_t = os.path.join(self.tmpdir.name, "tamper_k.sqlite")
        dek_t = os.path.join(self.tmpdir.name, "tamper_k.dpapi")
        vt = BiometricVault(db_t, dek_path=dek_t)
        vt.enroll("alice", [0.1] * 128, explicit_consent=True, modality="face")
        vt.close()
        with open(dek_t, "wb") as f:
            f.write(b"CORRUPT_DPAPI_BYTES")
        with self.assertRaises(RuntimeError):
            BiometricVault(db_t, dek_path=dek_t)

    # --- Finding D: Camera worker lifecycle truthfulness ---
    def test_finding_d_camera_worker_unexpected_kill_and_race_safety(self):
        cam = CameraService(max_queue_size=2)
        diag = cam.diagnose_cameras()
        if 0 not in diag.get("cameras", []):
            self.skipTest(f"REAL_HARDWARE_UNAVAILABLE: {diag}")
        st = cam.enable_camera(explicit_user_enable=True, camera_index=0, target_fps=2.0, owner_user_id="alice")
        self.assertEqual(st.state, CameraState.ACTIVE)
        self.assertIsNotNone(cam._proc)

        # Deliberately kill worker subprocess -> service MUST NOT remain ACTIVE
        cam._proc.kill()
        cam._proc.wait(timeout=3.0)
        st_dead = cam.get_status()
        self.assertFalse(st_dead.active)
        self.assertFalse(cam.is_active)
        self.assertEqual(st_dead.state, CameraState.ERROR)
        self.assertIsNone(st_dead.worker_pid)

        # Clean shutdown resets to OFF and allows restart
        self.assertEqual(cam.immediate_shutdown().state, CameraState.OFF)
        st_re = cam.enable_camera(explicit_user_enable=True, camera_index=0, target_fps=2.0, owner_user_id="alice")
        self.assertEqual(st_re.state, CameraState.ACTIVE)
        self.assertEqual(cam.immediate_shutdown().state, CameraState.OFF)

    # --- Finding E: Central runtime path configuration & traversal rejection ---
    def test_finding_e_runtime_paths_validation_and_traversal_blocked(self):
        rp = get_runtime_paths()
        self.assertEqual(rp.missing_resources(), [])

        # Path traversal outside project root must be rejected
        bad_cfg = os.path.join(self.tmpdir.name, "bad_paths.json")
        with open(bad_cfg, "w", encoding="utf-8") as f:
            json.dump({"project_root_relative_to_prod": "../..", "paths": {"evil": "../../../../../Windows/System32/cmd.exe"}}, f)
        with self.assertRaises(RuntimePathError):
            RuntimePathsConfig(config_path=bad_cfg, prod_root=PROD_ROOT)

        # Missing worker interpreter raises FileNotFoundError (never silent fallback)
        vad_bad = VoiceActivityService(worker_python=os.path.join(self.tmpdir.name, "missing_py.exe"))
        with self.assertRaises(FileNotFoundError):
            vad_bad.detect_speech(WAV_EN)


if __name__ == "__main__":
    unittest.main()
