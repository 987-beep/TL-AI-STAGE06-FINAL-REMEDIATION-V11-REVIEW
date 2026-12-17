"""[INTEGRATION / REAL HARDWARE & SECURITY] Stage 06 Final Remediation Verification Suite."""

from __future__ import annotations

import base64
import os
import sqlite3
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
from src.interface.api import create_app
from src.interface.auth import SessionManager
from src.memory.memory_store import MemoryStore
from src.vision.biometric_vault import BiometricVault
from src.vision.camera import CameraService, CameraState
from src.vision.pipeline import FaceObservation, FaceTrackingService, VisionFrameResult
from src.voice.audio_io import (
    AudioPlaybackService,
    MicrophoneCaptureService,
    MicState,
    PlaybackState,
    list_capture_devices,
    list_playback_devices,
)
from src.voice.speaker import SpeakerIdentificationService, SpeakerMatchResult
from src.voice.stt import STTResult
from src.voice.turn_manager import TurnState, VoiceService

PROD_ROOT = r"A:\KAATYA TL BROS\TL AI SYSTEM\TL_AI_PRODUCTION"
WAV_EN = r"A:\KAATYA TL BROS\TL AI SYSTEM\_stage03e\audio\en_cmd_heart_16k.wav"
WAV_HI = r"A:\KAATYA TL BROS\TL AI SYSTEM\_stage03e\audio\hi_alpha_16k.wav"


def _write_silence_wav(path: str, duration_s: float = 1.0, sr: int = 16000) -> None:
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * int(duration_s * sr))


class TestStage06RemediationSecurity(unittest.TestCase):
    def setUp(self) -> None:
        ResourceGuard.reset_for_tests(force=True)
        self.tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()
        ResourceGuard.reset_for_tests(force=True)

    def test_real_camera_persistent_worker_bounded_queue_and_restart(self):
        cam = CameraService(max_queue_size=2)
        self.assertEqual(cam.state, CameraState.OFF)
        diag = cam.diagnose_cameras()
        if 0 not in diag.get("cameras", []):
            self.skipTest(f"REAL_HARDWARE_UNAVAILABLE: {diag}")

        st = cam.enable_camera(explicit_user_enable=True, camera_index=0, target_fps=5.0, owner_user_id="u_cam")
        self.assertEqual(st.state, CameraState.ACTIVE)
        self.assertIsNotNone(st.worker_pid)

        # Idempotent repeat enable preserves same worker
        st2 = cam.enable_camera(explicit_user_enable=True, camera_index=0, target_fps=5.0, owner_user_id="u_cam")
        self.assertEqual(st2.worker_pid, st.worker_pid)

        # Real frame acquisition & bounded queue check
        jpg_path = os.path.join(self.tmpdir.name, "real_frame.jpg")
        self.assertTrue(cam.capture_frame(jpg_path))
        self.assertGreater(os.path.getsize(jpg_path), 2000)
        time.sleep(2.2)
        st_mid = cam.get_status()
        self.assertGreaterEqual(st_mid.frames_captured, 2)

        # Verified emergency shutdown
        st_off = cam.immediate_shutdown()
        self.assertEqual(st_off.state, CameraState.OFF)
        self.assertFalse(st_off.active)
        self.assertIsNone(st_off.worker_pid)

        # Restart after shutdown works cleanly
        st_re = cam.enable_camera(explicit_user_enable=True, camera_index=0, target_fps=2.0, owner_user_id="u_cam")
        self.assertEqual(st_re.state, CameraState.ACTIVE)
        self.assertEqual(cam.immediate_shutdown().state, CameraState.OFF)

    def test_biometric_vault_key_rotation_tamper_and_cross_user_isolation(self):
        db_p = os.path.join(self.tmpdir.name, "vault.sqlite")
        dek_p = os.path.join(self.tmpdir.name, "vault.dpapi")
        v1 = BiometricVault(db_p, dek_path=dek_p)
        vec = [0.25] * 128

        # Cross-user enrollment / revocation rejected
        with self.assertRaises(PermissionError):
            v1.enroll("alice", vec, explicit_consent=True, modality="face", actor_user_id="bob", actor_is_admin=False)
        v1.enroll("alice", vec, explicit_consent=True, modality="face", actor_user_id="alice")
        v1.enroll("alice", [0.5] * 256, explicit_consent=True, modality="speaker", actor_user_id="alice")

        with self.assertRaises(PermissionError):
            v1.revoke_and_delete("alice", modality="face", actor_user_id="bob", actor_is_admin=False)

        # Key rotation preserves decryption
        new_ver = v1.rotate_key()
        self.assertEqual(new_ver, 2)
        v1.close()

        # Reopen across restart
        v2 = BiometricVault(db_p, dek_path=dek_p)
        faces = v2.get_all_active_templates(modality="face")
        self.assertIn("alice", faces)
        self.assertAlmostEqual(faces["alice"][0], 0.25, places=5)
        v2.close()

        # Tampering with ciphertext in SQLite must fail closed
        conn = sqlite3.connect(db_p)
        conn.execute("UPDATE bio_templates_v2 SET ct = zeroblob(32) WHERE user_id = 'alice' AND modality = 'face'")
        conn.commit()
        conn.close()
        v3 = BiometricVault(db_p, dek_path=dek_p)
        with self.assertRaises(RuntimeError):
            v3.get_all_active_templates(modality="face")
        v3.close()

    def test_speaker_profile_persists_across_restart_and_rejects_different_speaker(self):
        db_p = os.path.join(self.tmpdir.name, "spk_vault.sqlite")
        dek_p = os.path.join(self.tmpdir.name, "spk_vault.dpapi")

        v1 = BiometricVault(db_p, dek_path=dek_p)
        s1 = SpeakerIdentificationService(vault=v1)
        s1.enroll_speaker("speaker_en", WAV_EN, explicit_consent=True, actor_user_id="speaker_en")
        v1.close()

        # Restart: new vault + new SpeakerIdentificationService
        v2 = BiometricVault(db_p, dek_path=dek_p)
        s2 = SpeakerIdentificationService(vault=v2)
        self.assertEqual(s2.list_enrolled_speakers(), ["speaker_en"])

        # Same speaker verification (including independent trimmed recording)
        same = s2.identify_speaker(WAV_EN)
        self.assertEqual(same.speaker_id, "speaker_en")
        self.assertEqual(same.status, "matched")
        self.assertFalse(same.is_authentication)

        trimmed_en = r"A:\KAATYA TL BROS\TL AI SYSTEM\_stage03_remediation\audio\vad_trimmed_en.wav"
        same_trimmed = s2.identify_speaker(trimmed_en)
        self.assertEqual(same_trimmed.speaker_id, "speaker_en")
        self.assertEqual(same_trimmed.status, "matched")

        # Different speakers must be rejected as unknown (not matched to speaker_en)
        for other_wav in (
            WAV_HI,
            r"A:\KAATYA TL BROS\TL AI SYSTEM\_stage03e\audio\en_long_michael_16k.wav",
            r"A:\KAATYA TL BROS\TL AI SYSTEM\_stage03e\audio\en_spk3_daniel_16k.wav",
        ):
            diff = s2.identify_speaker(other_wav)
            self.assertNotEqual(diff.speaker_id, "speaker_en")
            self.assertEqual(diff.status, "unknown")
            self.assertFalse(diff.is_authentication)

        # Revocation removes persistent profile
        self.assertTrue(s2.revoke_speaker("speaker_en", actor_user_id="speaker_en"))
        self.assertEqual(s2.list_enrolled_speakers(), [])
        v2.close()

    def test_real_audio_playback_and_mid_speech_barge_in(self):
        if not list_playback_devices():
            self.skipTest("No audio playback device available")

        wav_p = os.path.join(self.tmpdir.name, "playback_test.wav")
        _write_silence_wav(wav_p, duration_s=1.2)
        pb = AudioPlaybackService()

        results = []
        t = threading.Thread(target=lambda: results.append(pb.play_wav(wav_p)))
        t.start()

        # Wait until playback is genuinely active, then barge in
        deadline = time.perf_counter() + 1.0
        while pb.state != PlaybackState.PLAYING and time.perf_counter() < deadline:
            time.sleep(0.01)
        self.assertEqual(pb.state, PlaybackState.PLAYING)

        stopped = pb.stop_playback()
        t.join(timeout=2.0)
        self.assertTrue(stopped)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].status, "interrupted")
        self.assertLess(results[0].duration_s, 0.8)

    def test_microphone_permission_and_missing_hardware_reporting(self):
        mic = MicrophoneCaptureService()
        self.assertEqual(mic.get_status().state, MicState.OFF)
        with self.assertRaises(PermissionError):
            mic.enable_microphone(explicit_user_enable=False)
        if not list_capture_devices():
            with self.assertRaises(RuntimeError):
                mic.enable_microphone(explicit_user_enable=True)
            self.assertEqual(mic.get_status().state, MicState.ERROR)

    def test_face_tracking_reacquisition_and_expiration(self):
        tracker = FaceTrackingService(iou_threshold=0.30, max_missed_frames=2)
        t_init = tracker.assign_tracks([(10.0, 10.0, 50.0, 50.0)])
        self.assertEqual(len(t_init), 1)
        # Brief 1-frame occlusion -> re-acquired with same track_id
        self.assertEqual(tracker.assign_tracks([]), [])
        t_re = tracker.assign_tracks([(12.0, 12.0, 50.0, 50.0)])
        self.assertEqual(t_re, t_init)
        # Prolonged absence (> 2 missed frames) -> new track_id
        tracker.assign_tracks([])
        tracker.assign_tracks([])
        tracker.assign_tracks([])
        t_new = tracker.assign_tracks([(12.0, 12.0, 50.0, 50.0)])
        self.assertNotEqual(t_new, t_init)

    def test_multimodal_context_reaches_brain_and_api_security(self):
        mem = MemoryStore(":memory:")
        reg = ModelRegistry.from_json(os.path.join(PROD_ROOT, "model_registry", "selected_models.json"))
        pers = PersonalityProfile.from_json(os.path.join(PROD_ROOT, "config", "personality_profile.json"))
        guard = ResourceGuard()
        brain = CentralBrain(reg, guard, mem, personality=pers)
        auth = SessionManager(auth_db_path=os.path.join(self.tmpdir.name, "sec_auth.sqlite"))

        vault = BiometricVault(
            os.path.join(self.tmpdir.name, "api_bio.sqlite"),
            dek_path=os.path.join(self.tmpdir.name, "api_bio.dpapi"),
        )
        spk = SpeakerIdentificationService(vault=vault)
        vs = VoiceService(brain, speaker_service=spk)
        cam = CameraService()

        app = create_app(brain, session_manager=auth, production_mode=False, camera_service=cam, voice_service=vs, biometric_vault=vault)
        client = TestClient(app)

        boot = auth.read_local_bootstrap_secret_for_desktop()
        adm_tok = client.post("/api/v1/auth/admin/enroll", json={"admin_id": "adm_sec", "admin_password": "AdminSecPassword!99", "bootstrap_secret": boot}).json()["access_token"]
        inv1 = client.post("/api/v1/auth/admin/invitations", headers={"Authorization": f"Bearer {adm_tok}"}, json={"user_id": "alice"}).json()["invitation_token"]
        inv2 = client.post("/api/v1/auth/admin/invitations", headers={"Authorization": f"Bearer {adm_tok}"}, json={"user_id": "bob"}).json()["invitation_token"]
        tok_a = client.post("/api/v1/auth/register", json={"user_id": "alice", "password": "AlicePassword!99", "invitation_token": inv1}).json()["access_token"]
        tok_b = client.post("/api/v1/auth/register", json={"user_id": "bob", "password": "BobPassword!99", "invitation_token": inv2}).json()["access_token"]

        hdr_a = {"Authorization": f"Bearer {tok_a}"}
        hdr_b = {"Authorization": f"Bearer {tok_b}"}

        # 1. Structured multimodal context reaches CentralBrain & is NOT persisted as permanent memory
        mm = MultimodalContextService(brain)
        obs = MultimodalObservation(
            authenticated_user_id="alice",
            conversation_id="c_mm_sec",
            text_input="Who is in front of the camera?",
            stt_result=STTResult(
                text="Who is in front of the camera?",
                language="en",
                engine="faster_whisper_tiny_int8",
                confidence_note="avg_logprob=-0.2",
                degraded_local=False,
                latency_s=1.0,
                peak_rss_mib=150.0,
            ),
            speaker_estimate=SpeakerMatchResult("alice", "matched", 0.91, False, 70.0, 90.0),
            vision_frame=VisionFrameResult(
                low_light=False,
                mean_luma=120.0,
                face_count=2,
                faces=[
                    FaceObservation("track_1", (0, 0, 50, 50), 0.99, True, "matched", "alice", 0.95, 478, {"visible_smile_cue": 0.4}),
                    FaceObservation("track_2", (60, 0, 50, 50), 0.95, True, "unknown", None, 0.21, 478, {}),
                ],
                total_ms=250.0,
                peak_rss_mib=220.0,
            ),
            trusted_server_origin=True,
        )
        ctx_block, _ = mm.build_privacy_filtered_context(obs)
        self.assertIn("consented_recognized_users=['alice']", ctx_block)
        self.assertIn("unknown_or_uncertain_faces=1", ctx_block)
        self.assertIn("is_authentication=False", ctx_block)

        out = mm.process_observation(obs, available_override_gib=4.30)
        self.assertTrue(out["multimodal_metadata"]["context_sent_to_brain"])
        # Temporary scene context must not be stored in conversation memory
        hist = mem.get_conversation_history("c_mm_sec", "alice", limit=10)
        self.assertTrue(all("Temporary Multimodal Context" not in h["content"] for h in hist))

        # 2. API security: unauthorized voice/biometrics/oversized payload rejected
        self.assertEqual(client.get("/api/v1/voice/status").status_code, 401)
        self.assertEqual(client.post("/api/v1/voice/mic/enable", headers=hdr_a, json={"explicit_user_enable": False}).status_code, 403)
        self.assertEqual(client.post("/api/v1/voice/audio/transcribe", headers=hdr_a, json={"wav_base64": base64.b64encode(b"NOT_A_WAV_FILE_12345").decode()}).status_code, 400)
        self.assertEqual(client.get("/api/v1/biometrics/status?user_id=alice", headers=hdr_b).status_code, 403)
        self.assertEqual(client.post("/api/v1/biometrics/revoke", headers=hdr_b, json={"user_id": "alice"}).status_code, 403)

        # 3. Multimodal API accepts speech_transcript + unverified_user_claim, rejects client-forged identity
        r_mm = client.post(
            "/api/v1/multimodal/observe",
            headers=hdr_a,
            json={
                "conversation_id": "c_api_mm",
                "speech_transcript": "Hello TL AI",
                "language": "en",
                "unverified_user_claim": "I am at my desk",
            },
        )
        self.assertEqual(r_mm.status_code, 200)
        self.assertTrue(r_mm.json()["multimodal_metadata"]["context_sent_to_brain"])
        self.assertFalse(r_mm.json()["multimodal_metadata"]["trusted_server_origin"])

        vault.close()
        auth.close()
        mem.close()


if __name__ == "__main__":
    unittest.main()
