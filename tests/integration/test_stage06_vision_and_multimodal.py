"""[INTEGRATION / REAL OPENCV + MEDIAPIPE + DPAPI VAULT + MULTIMODAL] Stage 06 Vision tests."""

import os
import subprocess
import tempfile
import unittest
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
from src.vision.pipeline import VisionPipelineService

PROD_ROOT = r"A:\KAATYA TL BROS\TL AI SYSTEM\TL_AI_PRODUCTION"
IMG_P1 = r"A:\KAATYA TL BROS\TL AI SYSTEM\_stage03_remediation\test_images\opencv_lena_or_face1.jpg"
IMG_P2 = r"A:\KAATYA TL BROS\TL AI SYSTEM\_stage03_remediation\test_images\opencv_messi.jpg"


class TestStage06VisionAndMultimodal(unittest.TestCase):
    def setUp(self) -> None:
        ResourceGuard.reset_for_tests(force=True)
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()
        ResourceGuard.reset_for_tests(force=True)

    def test_camera_default_off_explicit_enable_invalid_index_and_shutdown(self):
        cam = CameraService()
        self.assertFalse(cam.is_active)
        with self.assertRaises(PermissionError):
            cam.enable_camera(explicit_user_enable=False)
        with self.assertRaises(PermissionError):
            cam.capture_frame(os.path.join(self.tmpdir.name, "f.jpg"))

        st = cam.enable_camera(explicit_user_enable=True, camera_index=99, target_fps=2.0)
        self.assertEqual(st.state, CameraState.ERROR)
        self.assertFalse(st.active)
        self.assertIsNotNone(st.last_error)

        st_off = cam.immediate_shutdown()
        self.assertEqual(st_off.state, CameraState.OFF)
        self.assertFalse(st_off.active)

    def test_biometric_vault_consent_encryption_and_revocation(self):
        db_p = os.path.join(self.tmpdir.name, "bio.sqlite")
        dek_p = os.path.join(self.tmpdir.name, "bio.dpapi")
        vault = BiometricVault(db_p, dek_path=dek_p)
        vec = [1.0] * 128

        with self.assertRaises(PermissionError):
            vault.enroll("u1", vec, explicit_consent=False)
        vault.enroll("u1", vec, explicit_consent=True)
        self.assertEqual(vault.list_enrolled_user_ids(), ["u1"])
        self.assertTrue(vault.revoke_and_delete("u1"))
        self.assertEqual(vault.list_enrolled_user_ids(), [])
        vault.close()

    def test_multi_person_tracking_enrolled_unknown_low_light_and_cues(self):
        vault = BiometricVault(os.path.join(self.tmpdir.name, "bio2.sqlite"))
        vis = VisionPipelineService(vault=vault)

        # Create clean 2-person composite and 0.45x low-light variant inside temp dir using _stage03d cv2
        p1_path = os.path.join(self.tmpdir.name, "p1.jpg")
        comp_path = os.path.join(self.tmpdir.name, "comp2.jpg")
        low_path = os.path.join(self.tmpdir.name, "comp2_low.jpg")
        prep_code = (
            "import cv2, numpy as np, sys\n"
            "im1 = cv2.resize(cv2.imread(sys.argv[1]), (320, 320))\n"
            "im2 = cv2.resize(cv2.imread(sys.argv[2]), (320, 320))\n"
            "cv2.imwrite(sys.argv[3], im1)\n"
            "comp = np.hstack([im1, im2])\n"
            "cv2.imwrite(sys.argv[4], comp)\n"
            "cv2.imwrite(sys.argv[5], np.clip(comp.astype(np.float32) * 0.45, 0, 255).astype(np.uint8))\n"
        )
        subprocess.run([vis.worker_python, "-c", prep_code, IMG_P1, IMG_P2, p1_path, comp_path, low_path], check=True)

        emb1 = vis.extract_single_face_embedding(p1_path)
        vault.enroll("enrolled_u1", emb1, explicit_consent=True)

        res1 = vis.analyze_frame(comp_path)
        self.assertEqual(res1.face_count, 2)
        self.assertFalse(res1.low_light)
        statuses = {f.identity_status for f in res1.faces}
        self.assertIn("matched", statuses)
        self.assertIn("unknown", statuses)
        self.assertTrue(all(f.landmarks_count == 478 for f in res1.faces))

        # Second frame maintains temporary track IDs
        res2 = vis.analyze_frame(comp_path)
        self.assertEqual([f.track_id for f in res1.faces], [f.track_id for f in res2.faces])

        # Low-light frame flagged properly
        res_low = vis.analyze_frame(low_path)
        self.assertTrue(res_low.low_light)

        # Revoke consent -> enrolled_u1 becomes unknown
        vault.revoke_and_delete("enrolled_u1")
        res_after = vis.analyze_frame(comp_path)
        self.assertTrue(all(f.identity_status == "unknown" for f in res_after.faces))
        vault.close()

    def test_multimodal_service_and_authenticated_api_endpoints(self):
        mem = MemoryStore(":memory:")
        reg = ModelRegistry.from_json(os.path.join(PROD_ROOT, "model_registry", "selected_models.json"))
        pers = PersonalityProfile.from_json(os.path.join(PROD_ROOT, "config", "personality_profile.json"))
        guard = ResourceGuard()
        brain = CentralBrain(reg, guard, mem, personality=pers)
        auth = SessionManager(auth_db_path=os.path.join(self.tmpdir.name, "mm_auth.sqlite"))
        client = TestClient(create_app(brain, session_manager=auth, production_mode=False))

        boot = auth.read_local_bootstrap_secret_for_desktop()
        adm_tok = client.post("/api/v1/auth/admin/enroll", json={"admin_id": "adm_mm", "admin_password": "AdminMMPassword!99", "bootstrap_secret": boot}).json()["access_token"]
        inv = client.post("/api/v1/auth/admin/invitations", headers={"Authorization": f"Bearer {adm_tok}"}, json={"user_id": "u_mm"}).json()["invitation_token"]
        u_tok = client.post("/api/v1/auth/register", json={"user_id": "u_mm", "password": "UserMMPassword!99", "invitation_token": inv}).json()["access_token"]
        hdr = {"Authorization": f"Bearer {u_tok}"}

        # Unauthenticated camera/multimodal rejected
        self.assertEqual(client.get("/api/v1/vision/camera/status").status_code, 401)
        self.assertEqual(client.post("/api/v1/vision/camera/enable", headers=hdr, json={"explicit_user_enable": True}).status_code, 200)
        self.assertEqual(client.post("/api/v1/vision/camera/shutdown", headers=hdr).status_code, 200)
        self.assertFalse(client.get("/api/v1/vision/camera/status", headers=hdr).json()["active"])

        # MultimodalContextService preserves non-auth & cloud-privacy guarantees
        mm = MultimodalContextService(brain)
        out = mm.process_observation(
            MultimodalObservation(authenticated_user_id="u_mm", conversation_id="c_mm", text_input="Explain CPU cache"),
            available_override_gib=4.30,
        )
        self.assertFalse(out["multimodal_metadata"]["speaker_used_as_auth"])
        self.assertFalse(out["multimodal_metadata"]["face_used_as_auth"])
        self.assertEqual(out["execution_target"], "denied")

        auth.close()
        mem.close()


if __name__ == "__main__":
    unittest.main()
