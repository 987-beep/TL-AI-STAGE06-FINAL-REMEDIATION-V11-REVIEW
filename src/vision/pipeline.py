"""Vision Intelligence pipeline: YuNet detection, temp tracking, SFace recognition & MediaPipe cues."""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from src.config.runtime_paths import get_runtime_paths
from src.vision.biometric_vault import BiometricVault

_VISION_WORKER_CODE = r"""
import json, sys, time
import cv2, numpy as np, psutil
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

img_path, yunet_p, sface_p, mp_p = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
img = cv2.imread(img_path)
if img is None:
    raise FileNotFoundError(f"Could not read image: {img_path}")

h, w = img.shape[:2]
mean_luma = float(np.mean(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)))
low_light = mean_luma < 65.0

t0 = time.perf_counter()
yunet = cv2.FaceDetectorYN.create(yunet_p, "", (w, h), 0.6, 0.3, 5000)
sface = cv2.FaceRecognizerSF.create(sface_p, "")
_, faces = yunet.detect(img)
det_ms = (time.perf_counter() - t0) * 1000.0

lm_opts = mp_vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=mp_p, delegate=mp_python.BaseOptions.Delegate.CPU),
    running_mode=mp_vision.RunningMode.IMAGE,
    num_faces=1,
    output_face_blendshapes=True,
)
landmarker = mp_vision.FaceLandmarker.create_from_options(lm_opts)

results = []
if faces is not None:
    for fc in faces:
        x, y, bw, bh = [float(v) for v in fc[:4]]
        det_score = float(fc[-1])
        aligned = sface.alignCrop(img, fc)
        emb = sface.feature(aligned).flatten().astype(np.float32)
        norm = float(np.linalg.norm(emb))
        if norm > 0:
            emb = emb / norm

        # YuNet-crop + upscale >= 256px for MediaPipe FaceLandmarker
        cx, cy = x + bw / 2.0, y + bh / 2.0
        side = max(bw, bh) * 1.9
        x1, y1 = max(0, int(round(cx - side / 2.0))), max(0, int(round(cy - side / 2.0)))
        x2, y2 = min(w, int(round(cx + side / 2.0))), min(h, int(round(cy + side / 2.0)))
        crop = img[y1:y2, x1:x2]
        cues = {}
        lm_count = 0
        if crop.size > 0:
            ch, cw = crop.shape[:2]
            if min(ch, cw) < 256:
                sc = 256.0 / float(min(ch, cw))
                crop = cv2.resize(crop, (int(round(cw * sc)), int(round(ch * sc))), interpolation=cv2.INTER_CUBIC)
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            mp_out = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if mp_out.face_landmarks:
                lm_count = len(mp_out.face_landmarks[0])
            if mp_out.face_blendshapes:
                bs = {c.category_name: float(c.score) for c in mp_out.face_blendshapes[0]}
                smile = round((bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0)) / 2.0, 3)
                blink = round((bs.get("eyeBlinkLeft", 0.0) + bs.get("eyeBlinkRight", 0.0)) / 2.0, 3)
                brow_up = round((bs.get("browInnerUp", 0.0) + bs.get("browOuterUpLeft", 0.0)) / 2.0, 3)
                cues = {"visible_smile_cue": smile, "eye_closure_cue": blink, "brow_raise_cue": brow_up}

        results.append({
            "bbox": [round(x, 1), round(y, 1), round(bw, 1), round(bh, 1)],
            "det_score": round(det_score, 4),
            "quality_ok": min(bw, bh) >= 32.0 and not low_light,
            "landmarks_count": lm_count,
            "cues": cues,
            "embedding": [round(float(v), 6) for v in emb],
        })

rss_mib = round(psutil.Process().memory_info().rss / (1024 ** 2), 1)
print(json.dumps({
    "image_shape": [h, w],
    "mean_luma": round(mean_luma, 1),
    "low_light": low_light,
    "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    "det_ms": round(det_ms, 2),
    "peak_rss_mib": rss_mib,
    "faces": results,
}))
"""


@dataclass(frozen=True)
class FaceObservation:
    track_id: str          # Temporary track ID (never proof of permanent identity)
    bbox: Tuple[float, float, float, float]
    det_score: float
    quality_ok: bool
    identity_status: str   # matched | uncertain | unknown
    recognized_user_id: Optional[str]
    recognition_similarity: float
    landmarks_count: int
    expression_cues: Dict[str, float]


@dataclass(frozen=True)
class VisionFrameResult:
    low_light: bool
    mean_luma: float
    face_count: int
    faces: List[FaceObservation]
    total_ms: float
    peak_rss_mib: float


def _bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class FaceTrackingService:
    """Maintains temporary multi-person track IDs with bounded missed-frame reacquisition."""

    def __init__(self, iou_threshold: float = 0.30, max_missed_frames: int = 3) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max(0, max_missed_frames)
        self._next_id = 1
        self._active_tracks: Dict[str, Tuple[float, float, float, float]] = {}
        self._missed_counts: Dict[str, int] = {}

    def assign_tracks(self, bboxes: List[Tuple[float, float, float, float]]) -> List[str]:
        assigned: List[str] = []
        new_tracks: Dict[str, Tuple[float, float, float, float]] = {}
        new_missed: Dict[str, int] = {}
        used_prev: set[str] = set()
        for box in bboxes:
            best_tid, best_iou = None, 0.0
            for tid, prev_box in self._active_tracks.items():
                if tid in used_prev:
                    continue
                iou = _bbox_iou(box, prev_box)
                if iou >= self.iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_tid = tid
            if best_tid is None:
                best_tid = f"track_{self._next_id}"
                self._next_id += 1
            else:
                used_prev.add(best_tid)
            assigned.append(best_tid)
            new_tracks[best_tid] = box
            new_missed[best_tid] = 0

        # Retain temporarily occluded tracks up to max_missed_frames for reacquisition
        for tid, prev_box in self._active_tracks.items():
            if tid not in used_prev:
                missed = self._missed_counts.get(tid, 0) + 1
                if missed <= self.max_missed_frames:
                    new_tracks[tid] = prev_box
                    new_missed[tid] = missed

        self._active_tracks = new_tracks
        self._missed_counts = new_missed
        return assigned


class VisionPipelineService:
    """Coordinates YuNet detection, temporary tracking, SFace recognition & MediaPipe cues."""

    def __init__(
        self,
        vault: Optional[BiometricVault] = None,
        worker_python: Optional[str] = None,
        yunet_path: Optional[str] = None,
        sface_path: Optional[str] = None,
        mp_task_path: Optional[str] = None,
        match_threshold: float = 0.45,
        uncertain_threshold: float = 0.363,
    ) -> None:
        rp = get_runtime_paths()
        self.vault = vault
        self.worker_python = worker_python or rp.get("vision_python")
        self.yunet_path = yunet_path or rp.get("yunet_onnx")
        self.sface_path = sface_path or rp.get("sface_onnx")
        self.mp_task_path = mp_task_path or rp.get("mediapipe_face_landmarker")
        self.match_threshold = match_threshold
        self.uncertain_threshold = uncertain_threshold
        self.tracker = FaceTrackingService()

    def _run_worker(self, image_path: str) -> dict:
        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        for label, p in (
            ("vision_python", self.worker_python),
            ("yunet_onnx", self.yunet_path),
            ("sface_onnx", self.sface_path),
            ("mediapipe_face_landmarker", self.mp_task_path),
        ):
            if not os.path.isfile(p):
                raise FileNotFoundError(f"Configured vision resource '{label}' missing: {p}")
        p = subprocess.run(
            [self.worker_python, "-c", _VISION_WORKER_CODE, image_path, self.yunet_path, self.sface_path, self.mp_task_path],
            capture_output=True,
            text=True,
            timeout=30.0,
        )
        if p.returncode != 0:
            raise RuntimeError(f"Vision worker failed: {p.stderr.strip()}")
        return json.loads(p.stdout.strip().splitlines()[-1])

    def extract_single_face_embedding(self, image_path: str) -> List[float]:
        raw = self._run_worker(image_path)
        faces = raw.get("faces", [])
        if len(faces) != 1:
            raise ValueError(f"Expected exactly 1 face for enrollment, found {len(faces)}")
        return [float(v) for v in faces[0]["embedding"]]

    def analyze_frame(self, image_path: str, allow_recognition: bool = True) -> VisionFrameResult:
        raw = self._run_worker(image_path)
        faces_raw = raw.get("faces", [])
        bboxes = [tuple(float(v) for v in f["bbox"]) for f in faces_raw]  # type: ignore[misc]
        track_ids = self.tracker.assign_tracks(bboxes)  # type: ignore[arg-type]

        enrolled = (
            self.vault.get_all_active_templates(modality="face")
            if (allow_recognition and self.vault is not None)
            else {}
        )
        observations: List[FaceObservation] = []
        for idx, f in enumerate(faces_raw):
            emb = [float(v) for v in f["embedding"]]
            best_uid: Optional[str] = None
            best_sim = 0.0
            for uid, ref in enrolled.items():
                sim = float(sum(a * b for a, b in zip(emb, ref)))
                if sim > best_sim:
                    best_sim = sim
                    best_uid = uid

            if enrolled and best_sim >= self.match_threshold and f["quality_ok"]:
                id_status = "matched"
                rec_uid = best_uid
            elif enrolled and best_sim >= self.uncertain_threshold:
                id_status = "uncertain"
                rec_uid = None
            else:
                id_status = "unknown"
                rec_uid = None

            observations.append(
                FaceObservation(
                    track_id=track_ids[idx],
                    bbox=bboxes[idx],  # type: ignore[arg-type]
                    det_score=float(f["det_score"]),
                    quality_ok=bool(f["quality_ok"]),
                    identity_status=id_status,
                    recognized_user_id=rec_uid,
                    recognition_similarity=round(best_sim, 4),
                    landmarks_count=int(f["landmarks_count"]),
                    expression_cues=dict(f["cues"]),
                )
            )

        return VisionFrameResult(
            low_light=bool(raw["low_light"]),
            mean_luma=float(raw["mean_luma"]),
            face_count=len(observations),
            faces=observations,
            total_ms=float(raw["total_ms"]),
            peak_rss_mib=float(raw["peak_rss_mib"]),
        )
