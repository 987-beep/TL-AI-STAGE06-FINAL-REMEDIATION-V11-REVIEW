"""Authenticated, versioned FastAPI + Pydantic backend API for TL AI Command Centre."""

from __future__ import annotations

import base64
import binascii
import os
from typing import Any, Dict, List, Optional
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from src.brain.central_brain import CentralBrain
from src.brain.multimodal import MultimodalContextService, MultimodalObservation
from src.config.scratch import create_scratch_file
from src.integrations.online_providers import CloudConsent
from src.interface.auth import AuthError, EnrollmentConflictError, Principal, SessionManager
from src.vision.biometric_vault import BiometricVault
from src.vision.camera import CameraService
from src.vision.pipeline import VisionFrameResult, VisionPipelineService
from src.voice.audio_io import list_capture_devices, list_playback_devices
from src.voice.stt import STTResult
from src.voice.turn_manager import VoiceService


class UserRegisterRequest(BaseModel):
    """User registration request: requires admin-issued invitation_token; forbids role."""
    model_config = ConfigDict(extra="forbid")
    user_id: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=8, max_length=128)
    invitation_token: str = Field(..., min_length=16, max_length=256)


class UserLoginRequest(BaseModel):
    """User login request: strictly rejects extra fields such as 'role'."""
    model_config = ConfigDict(extra="forbid")
    user_id: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=8, max_length=128)


class InvitationCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: str = Field(..., min_length=1, max_length=64)
    role: str = Field(default="user", pattern="^user$")
    ttl_seconds: int = Field(default=900, ge=30, le=86400)


class AdminEnrollRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    admin_id: str = Field(..., min_length=1, max_length=64)
    admin_password: str = Field(..., min_length=10, max_length=128)
    bootstrap_secret: str = Field(..., min_length=16, max_length=256)


class AdminLoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    admin_id: str = Field(..., min_length=1, max_length=64)
    admin_password: str = Field(..., min_length=10, max_length=128)


class CloudConsentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    consent_id: str = Field(..., min_length=1, max_length=64)
    provider_id: str = Field(..., min_length=1, max_length=64)
    approved: bool


class MessageRequest(BaseModel):
    user_id: Optional[str] = Field(default=None, min_length=1, max_length=64)
    conversation_id: str = Field(..., min_length=1, max_length=64)
    message: str = Field(..., min_length=1, max_length=8000)
    language: Optional[str] = Field(default=None, pattern="^(en|hi|hinglish)$")
    cloud_consent: Optional[CloudConsentInput] = None


class TaskRequest(BaseModel):
    """Task request: forbids client-supplied permission_granted to prevent privilege bypass."""
    model_config = ConfigDict(extra="forbid")
    user_id: Optional[str] = Field(default=None, min_length=1, max_length=64)
    conversation_id: str = Field(default="")
    description: str = Field(..., min_length=1, max_length=2000)
    task_type: str = Field(..., min_length=1, max_length=64)
    idempotency_key: Optional[str] = Field(default=None, max_length=128)


class WorkerToggleRequest(BaseModel):
    enabled: bool


class PersonalityUpdateRequest(BaseModel):
    default_language: Optional[str] = Field(default=None, pattern="^(en|hi|hinglish)$")
    concise_by_default: Optional[bool] = None
    tone: Optional[List[str]] = None


class CameraEnableRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    explicit_user_enable: bool
    camera_index: int = Field(default=0, ge=0, le=10)
    width: int = Field(default=640, ge=160, le=1920)
    height: int = Field(default=480, ge=120, le=1080)
    target_fps: float = Field(default=2.0, ge=0.5, le=5.0)


class MultimodalObserveRequest(BaseModel):
    """Client multimodal request: forbids client-supplied biometric identity claims."""

    model_config = ConfigDict(extra="forbid")
    conversation_id: str = Field(..., min_length=1, max_length=64)
    text_input: Optional[str] = Field(default=None, min_length=1, max_length=8000)
    speech_transcript: Optional[str] = Field(default=None, min_length=1, max_length=8000)
    language: str = Field(default="en", pattern="^(en|hi|hinglish)$")
    include_live_camera_frame: bool = False
    unverified_user_claim: Optional[str] = Field(default=None, max_length=400)
    cloud_consent: Optional[CloudConsentInput] = None


class MicEnableRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    explicit_user_enable: bool
    device_id: int = Field(default=0, ge=0, le=16)
    sample_rate: int = Field(default=16000, ge=8000, le=48000)
    max_duration_s: float = Field(default=10.0, ge=1.0, le=30.0)


class TTSSpeakRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(..., min_length=1, max_length=2000)
    language: str = Field(default="en", pattern="^(en|hi|hinglish)$")
    play_audio: bool = False
    device_id: Optional[int] = Field(default=None, ge=0, le=16)


class AudioTranscribeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    wav_base64: str = Field(..., min_length=16, max_length=2_800_000)
    language: str = Field(default="en", pattern="^(en|hi|hinglish)$")


class BiometricRevokeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: Optional[str] = Field(default=None, min_length=1, max_length=64)
    modality: Optional[str] = Field(default=None, pattern="^(face|speaker)$")


def create_app(
    brain: CentralBrain,
    session_manager: SessionManager,
    production_mode: bool = True,
    camera_service: Optional[CameraService] = None,
    voice_service: Optional[VoiceService] = None,
    biometric_vault: Optional[BiometricVault] = None,
) -> FastAPI:
    if session_manager is None or not isinstance(session_manager, SessionManager):
        raise RuntimeError("create_app() requires an explicit SessionManager; silent in-memory fallback is forbidden")
    if production_mode and not session_manager.production_mode:
        raise RuntimeError("Production app refuses non-production (in-memory/ephemeral) SessionManager")
    auth_mgr = session_manager
    cam_svc = camera_service or CameraService()
    voice_svc = voice_service or VoiceService(brain)
    bio_vault = biometric_vault or voice_svc.speaker.vault
    vis_pipeline = VisionPipelineService(vault=bio_vault)
    mm_svc = MultimodalContextService(brain)
    app = FastAPI(title="TL AI SYSTEM Backend API", version="1.7.0")
    app.state.session_manager = auth_mgr

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:1420", "http://127.0.0.1:1420", "tauri://localhost"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )

    def require_principal(authorization: Optional[str] = Header(default=None)) -> Principal:
        try:
            return auth_mgr.verify_token(authorization)
        except AuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc))

    def require_admin(principal: Principal = Depends(require_principal)) -> Principal:
        if principal.role != "admin":
            raise HTTPException(status_code=403, detail="Admin role required")
        return principal

    def _assert_not_spoofed(principal: Principal, claimed_user_id: Optional[str]) -> str:
        if claimed_user_id is not None and claimed_user_id != principal.user_id:
            raise HTTPException(status_code=403, detail="Identity spoofing rejected: user_id does not match session")
        return principal.user_id

    @app.post("/api/v1/auth/admin/invitations")
    def create_invitation(
        req: InvitationCreateRequest,
        principal: Principal = Depends(require_admin),
    ) -> Dict[str, Any]:
        try:
            inv = auth_mgr.create_user_invitation(
                admin_id=principal.user_id,
                target_user_id=req.user_id,
                role=req.role,
                ttl_seconds=req.ttl_seconds,
            )
            return {
                "invitation_id": inv.invitation_id,
                "user_id": inv.user_id,
                "role": inv.role,
                "expires_ts": inv.expires_ts,
                "invitation_token": inv.invitation_token,
            }
        except EnrollmentConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/v1/auth/admin/invitations/{invitation_id}/revoke")
    def revoke_invitation(
        invitation_id: str,
        principal: Principal = Depends(require_admin),
    ) -> Dict[str, str]:
        try:
            auth_mgr.revoke_user_invitation(invitation_id)
            return {"status": "revoked", "invitation_id": invitation_id}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/v1/auth/register")
    def register_user(req: UserRegisterRequest) -> Dict[str, str]:
        try:
            token = auth_mgr.register_user(req.user_id, req.password, req.invitation_token)
            return {"access_token": token, "token_type": "bearer", "user_id": req.user_id, "role": "user"}
        except AuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/v1/auth/login")
    def login_user(req: UserLoginRequest) -> Dict[str, str]:
        try:
            token = auth_mgr.authenticate_user(req.user_id, req.password)
            return {"access_token": token, "token_type": "bearer", "user_id": req.user_id, "role": "user"}
        except AuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc))

    @app.post("/api/v1/auth/admin/enroll")
    def enroll_first_admin(req: AdminEnrollRequest) -> Dict[str, str]:
        try:
            token = auth_mgr.enroll_first_admin(req.admin_id, req.admin_password, req.bootstrap_secret)
            return {"access_token": token, "token_type": "bearer", "user_id": req.admin_id, "role": "admin"}
        except EnrollmentConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except AuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/v1/auth/admin/login")
    def login_admin(req: AdminLoginRequest) -> Dict[str, str]:
        try:
            token = auth_mgr.authenticate_admin(req.admin_id, req.admin_password)
            return {"access_token": token, "token_type": "bearer", "user_id": req.admin_id, "role": "admin"}
        except AuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc))

    @app.post("/api/v1/auth/logout")
    def logout_session(principal: Principal = Depends(require_principal)) -> Dict[str, str]:
        auth_mgr.revoke_token(principal)
        return {"status": "revoked"}

    @app.post("/api/v1/messages")
    def submit_message(req: MessageRequest, principal: Principal = Depends(require_principal)) -> Dict[str, Any]:
        uid = _assert_not_spoofed(principal, req.user_id)
        consent: Optional[CloudConsent] = None
        if req.cloud_consent is not None and req.cloud_consent.approved:
            consent = CloudConsent.grant_for_query(
                consent_id=req.cloud_consent.consent_id,
                user_id=uid,
                provider_id=req.cloud_consent.provider_id,
                user_query=req.message,
            )
        try:
            return brain.submit_message(
                user_id=uid,
                conversation_id=req.conversation_id,
                message=req.message,
                language=req.language,
                cloud_consent=consent,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/v1/conversations/{conversation_id}/history")
    def get_conversation_history(
        conversation_id: str,
        user_id: Optional[str] = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
        principal: Principal = Depends(require_principal),
    ) -> Dict[str, Any]:
        uid = _assert_not_spoofed(principal, user_id)
        try:
            items = brain.memory_store.get_conversation_history(conversation_id, uid, limit=limit)
            return {"conversation_id": conversation_id, "messages": items}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))

    @app.get("/api/v1/users/{user_id}/memories")
    def get_approved_memories(
        user_id: str,
        category: Optional[str] = None,
        principal: Principal = Depends(require_principal),
    ) -> Dict[str, Any]:
        uid = _assert_not_spoofed(principal, user_id)
        mems = brain.memory_store.get_approved_memories(uid, category=category)
        return {
            "user_id": uid,
            "memories": [
                {
                    "memory_id": m.memory_id,
                    "category": m.category,
                    "content": m.content,
                    "provenance": m.provenance,
                    "created_ts": m.created_ts,
                }
                for m in mems
            ],
        }

    @app.post("/api/v1/tasks")
    def submit_task(req: TaskRequest, principal: Principal = Depends(require_principal)) -> Dict[str, Any]:
        uid = _assert_not_spoofed(principal, req.user_id)
        # Server-side authorization ONLY: never accept client-provided permission_granted
        server_permission = principal.role == "admin"
        try:
            t = brain.orchestrator.submit_task(
                user_id=uid,
                description=req.description,
                task_type=req.task_type,
                conversation_id=req.conversation_id,
                idempotency_key=req.idempotency_key,
                permission_granted=server_permission,
            )
            return {
                "task_id": t.task_id,
                "status": t.status.value,
                "worker_id": t.worker_id,
                "model_id": t.model_id,
                "result": t.result,
                "error": t.error,
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=429, detail=str(exc))

    @app.get("/api/v1/tasks/{task_id}")
    def get_task_status(
        task_id: str,
        user_id: Optional[str] = Query(default=None),
        principal: Principal = Depends(require_principal),
    ) -> Dict[str, Any]:
        uid = _assert_not_spoofed(principal, user_id)
        try:
            t = brain.memory_store.get_task(task_id, user_id=uid)
            if t is None:
                raise HTTPException(status_code=404, detail="Task not found")
            return t
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))

    @app.post("/api/v1/tasks/{task_id}/cancel")
    def cancel_task(
        task_id: str,
        user_id: Optional[str] = Query(default=None),
        principal: Principal = Depends(require_principal),
    ) -> Dict[str, Any]:
        uid = _assert_not_spoofed(principal, user_id)
        try:
            t = brain.orchestrator.cancel_task(task_id, user_id=uid)
            return {"task_id": t.task_id, "status": t.status.value}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))

    @app.get("/api/v1/workers")
    def list_workers(principal: Principal = Depends(require_principal)) -> Dict[str, Any]:
        return {"workers": brain.orchestrator.list_workers()}

    @app.post("/api/v1/workers/{worker_id}/toggle")
    def toggle_worker(
        worker_id: str,
        req: WorkerToggleRequest,
        principal: Principal = Depends(require_admin),
    ) -> Dict[str, Any]:
        try:
            w = brain.orchestrator.set_worker_enabled(worker_id, req.enabled)
            return {"worker_id": w.worker_id, "enabled": w.enabled}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/v1/models")
    def list_models(principal: Principal = Depends(require_principal)) -> Dict[str, Any]:
        snap = brain.resource_guard.read_host_memory()
        out = []
        for spec in brain.registry.active_candidates():
            if spec.estimated_rss_mib <= 0:
                out.append({
                    "model_id": spec.model_id,
                    "filename": spec.filename,
                    "role": spec.role.value,
                    "selection_tier": spec.selection_tier,
                    "status": spec.status,
                    "estimated_rss_mib": spec.estimated_rss_mib,
                    "required_preload_gib": None,
                    "loadable_now": False,
                    "note": "Companion file (RSS included in parent model)",
                })
                continue
            dec = brain.resource_guard.can_load(
                spec.model_id,
                spec.estimated_rss_mib,
                is_primary_llm=(spec.role.value in ("primary_router_llm", "gated_reasoning_llm")),
                exclusive_heavy=(spec.role.value == "vision_language"),
                safety_margin_gib=spec.safety_margin_gib,
                available_override_gib=snap.available_gib,
            )
            out.append({
                "model_id": spec.model_id,
                "filename": spec.filename,
                "role": spec.role.value,
                "selection_tier": spec.selection_tier,
                "status": spec.status,
                "estimated_rss_mib": spec.estimated_rss_mib,
                "required_preload_gib": dec.required_preload_gib,
                "loadable_now": dec.allowed,
            })
        return {"host_available_gib": snap.available_gib, "models": out}

    @app.get("/api/v1/resources/status")
    def resource_status(principal: Principal = Depends(require_principal)) -> Dict[str, Any]:
        snap = brain.resource_guard.read_host_memory()
        return {
            "total_gib": snap.total_gib,
            "available_gib": snap.available_gib,
            "used_percent": snap.used_percent,
            "min_reserve_gib": brain.resource_guard.min_available_ram_gib,
            "active_models": brain.resource_guard.active_models,
            "active_primary_llm": brain.resource_guard.active_primary_llm,
            "providers": brain.provider_router.list_status(),
        }

    @app.put("/api/v1/personality")
    def update_personality(
        req: PersonalityUpdateRequest,
        principal: Principal = Depends(require_admin),
    ) -> Dict[str, Any]:
        updates = {k: v for k, v in req.model_dump().items() if v is not None}
        try:
            brain.personality.update(**updates)
            return brain.personality.to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/v1/health")
    def public_minimal_health() -> Dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/v1/health/detailed")
    def detailed_admin_health(principal: Principal = Depends(require_admin)) -> Dict[str, Any]:
        return brain.get_system_health()

    @app.get("/api/v1/vision/camera/status")
    def camera_status(principal: Principal = Depends(require_principal)) -> Dict[str, Any]:
        st = cam_svc.get_status()
        return {
            "state": st.state.value,
            "active": st.active,
            "camera_index": st.camera_index,
            "width": st.width,
            "height": st.height,
            "target_fps": st.target_fps,
            "frames_captured": st.frames_captured,
            "dropped_frames": st.dropped_frames,
            "owner_user_id": st.owner_user_id,
            "last_error": st.last_error,
        }

    @app.post("/api/v1/vision/camera/enable")
    def camera_enable(req: CameraEnableRequest, principal: Principal = Depends(require_principal)) -> Dict[str, Any]:
        try:
            st = cam_svc.enable_camera(
                explicit_user_enable=req.explicit_user_enable,
                camera_index=req.camera_index,
                width=req.width,
                height=req.height,
                target_fps=req.target_fps,
                owner_user_id=principal.user_id,
            )
            return {
                "state": st.state.value,
                "active": st.active,
                "camera_index": st.camera_index,
                "target_fps": st.target_fps,
                "last_error": st.last_error,
            }
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))

    @app.post("/api/v1/vision/camera/shutdown")
    def camera_shutdown(principal: Principal = Depends(require_principal)) -> Dict[str, Any]:
        try:
            st = cam_svc.immediate_shutdown(
                actor_user_id=principal.user_id,
                actor_is_admin=(principal.role == "admin"),
            )
            return {"state": st.state.value, "active": st.active, "last_error": st.last_error}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))

    @app.post("/api/v1/multimodal/observe")
    def multimodal_observe(req: MultimodalObserveRequest, principal: Principal = Depends(require_principal)) -> Dict[str, Any]:
        if not req.text_input and not req.speech_transcript:
            raise HTTPException(status_code=422, detail="Either text_input or speech_transcript is required")

        stt_obj: Optional[STTResult] = None
        if req.speech_transcript:
            stt_obj = STTResult(
                text=req.speech_transcript,
                language=req.language,
                engine="api_transcript",
                confidence_note="api_transcript",
                degraded_local=(req.language == "hinglish"),
                latency_s=0.0,
                peak_rss_mib=0.0,
            )

        vis_obj: Optional[VisionFrameResult] = None
        trusted_server = False
        if req.include_live_camera_frame:
            cam_st = cam_svc.get_status()
            if not cam_st.active:
                raise HTTPException(status_code=409, detail="Camera is OFF; enable explicitly before requesting live vision observation")
            if cam_st.owner_user_id and cam_st.owner_user_id != principal.user_id and principal.role != "admin":
                raise HTTPException(status_code=403, detail="Active camera is owned by another user")
            tmp_jpg = create_scratch_file(suffix=".jpg", prefix="tl_mm_cam_")
            try:
                if not cam_svc.capture_frame(tmp_jpg):
                    raise HTTPException(status_code=503, detail="Failed to acquire live camera frame")
                vis_obj = vis_pipeline.analyze_frame(tmp_jpg, allow_recognition=True)
                trusted_server = True
            finally:
                if os.path.exists(tmp_jpg):
                    os.remove(tmp_jpg)

        consent_obj = (
            CloudConsent(
                consent_id=req.cloud_consent.consent_id,
                user_id=principal.user_id,
                approved_provider_id=req.cloud_consent.provider_id,
                approved=req.cloud_consent.approved,
            )
            if req.cloud_consent is not None
            else None
        )
        obs = MultimodalObservation(
            authenticated_user_id=principal.user_id,
            conversation_id=req.conversation_id,
            text_input=req.text_input,
            stt_result=stt_obj,
            vision_frame=vis_obj,
            trusted_server_origin=trusted_server,
            unverified_user_claim=req.unverified_user_claim,
        )
        try:
            return mm_svc.process_observation(obs, cloud_consent=consent_obj)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/v1/voice/status")
    def voice_status(principal: Principal = Depends(require_principal)) -> Dict[str, Any]:
        mst = voice_svc.mic.get_status()
        return {
            "turn_state": voice_svc.state.value,
            "playback_state": voice_svc.tts.playback.state.value,
            "microphone": {
                "state": mst.state.value,
                "active": mst.active,
                "generation_id": mst.generation_id,
                "owner_user_id": mst.owner_user_id,
                "overflow_chunks": mst.overflow_chunks,
                "last_error": mst.last_error,
            },
            "capture_devices": [{"id": d.device_id, "name": d.name} for d in list_capture_devices()],
            "playback_devices": [{"id": d.device_id, "name": d.name} for d in list_playback_devices()],
        }

    @app.post("/api/v1/voice/mic/enable")
    def voice_mic_enable(req: MicEnableRequest, principal: Principal = Depends(require_principal)) -> Dict[str, Any]:
        try:
            st = voice_svc.mic.enable_microphone(
                explicit_user_enable=req.explicit_user_enable,
                device_id=req.device_id,
                sample_rate=req.sample_rate,
                owner_user_id=principal.user_id,
                actor_is_admin=(principal.role == "admin"),
                max_duration_s=req.max_duration_s,
            )
            return {
                "state": st.state.value,
                "active": st.active,
                "device_id": st.device_id,
                "generation_id": st.generation_id,
            }
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    @app.post("/api/v1/voice/mic/shutdown")
    def voice_mic_shutdown(principal: Principal = Depends(require_principal)) -> Dict[str, Any]:
        try:
            st = voice_svc.mic.immediate_shutdown(
                actor_user_id=principal.user_id,
                actor_is_admin=(principal.role == "admin"),
            )
            return {"state": st.state.value, "active": st.active}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))

    @app.post("/api/v1/voice/audio/transcribe")
    def voice_audio_transcribe(req: AudioTranscribeRequest, principal: Principal = Depends(require_principal)) -> Dict[str, Any]:
        try:
            raw = base64.b64decode(req.wav_base64, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(status_code=400, detail="Invalid base64 WAV payload")
        if len(raw) > 2 * 1024 * 1024 or raw[:4] != b"RIFF":
            raise HTTPException(status_code=400, detail="Payload must be a valid RIFF/WAV file <= 2 MiB")
        tmp_wav = create_scratch_file(suffix=".wav", prefix="tl_api_stt_")
        try:
            with open(tmp_wav, "wb") as f:
                f.write(raw)
            res = voice_svc.stt.transcribe(tmp_wav, language=req.language)
            return {
                "text": res.text,
                "language": res.language,
                "engine": res.engine,
                "degraded_local": res.degraded_local,
                "latency_s": res.latency_s,
            }
        finally:
            if os.path.exists(tmp_wav):
                os.remove(tmp_wav)

    @app.post("/api/v1/voice/tts/speak")
    def voice_tts_speak(req: TTSSpeakRequest, principal: Principal = Depends(require_principal)) -> Dict[str, Any]:
        tmp_wav = create_scratch_file(suffix=".wav", prefix="tl_api_tts_")
        try:
            res = voice_svc.tts.synthesize(
                text=req.text,
                output_wav=tmp_wav,
                language=req.language,
                play_audio=req.play_audio,
                playback_device_id=req.device_id,
            )
            return {
                "status": res.status,
                "engine": res.engine,
                "language": res.language,
                "audio_bytes": res.audio_bytes,
                "playback_status": res.playback_status,
                "playback_device": res.playback_device,
                "note": res.note,
            }
        finally:
            if os.path.exists(tmp_wav):
                os.remove(tmp_wav)

    @app.post("/api/v1/voice/tts/stop")
    def voice_tts_stop(principal: Principal = Depends(require_principal)) -> Dict[str, Any]:
        try:
            gen = voice_svc.barge_in(
                actor_user_id=principal.user_id,
                actor_is_admin=(principal.role == "admin"),
            )
            return {"interrupted": True, "generation_id": gen, "turn_state": voice_svc.state.value}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))

    @app.post("/api/v1/voice/shutdown")
    def voice_shutdown(principal: Principal = Depends(require_principal)) -> Dict[str, Any]:
        try:
            voice_svc.shutdown(
                actor_user_id=principal.user_id,
                actor_is_admin=(principal.role == "admin"),
            )
            return {"turn_state": voice_svc.state.value, "mic_active": voice_svc.mic.get_status().active}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))

    @app.get("/api/v1/biometrics/status")
    def biometrics_status(
        user_id: Optional[str] = Query(default=None),
        principal: Principal = Depends(require_principal),
    ) -> Dict[str, Any]:
        uid = _assert_not_spoofed(principal, user_id)
        return {
            "user_id": uid,
            "face": bio_vault.get_consent_record(uid, modality="face", actor_user_id=principal.user_id, actor_is_admin=(principal.role == "admin")),
            "speaker": bio_vault.get_consent_record(uid, modality="speaker", actor_user_id=principal.user_id, actor_is_admin=(principal.role == "admin")),
        }

    @app.post("/api/v1/biometrics/revoke")
    def biometrics_revoke(req: BiometricRevokeRequest, principal: Principal = Depends(require_principal)) -> Dict[str, Any]:
        uid = _assert_not_spoofed(principal, req.user_id)
        try:
            deleted = bio_vault.revoke_and_delete(
                user_id=uid,
                modality=req.modality,
                actor_user_id=principal.user_id,
                actor_is_admin=(principal.role == "admin"),
            )
            return {"user_id": uid, "modality": req.modality or "all", "deleted": deleted}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))

    return app
