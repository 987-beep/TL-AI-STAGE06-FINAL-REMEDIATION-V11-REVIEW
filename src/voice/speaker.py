"""Consent-based Speaker Identification via WeSpeaker ResNet34-LM + encrypted BiometricVault persistence."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Optional

from src.config.runtime_paths import get_runtime_paths
from src.vision.biometric_vault import BiometricVault

_SPEAKER_EMB_WORKER = r"""
import json, sys, time
import numpy as np, onnxruntime as ort, psutil, soundfile as sf

model_path, wav_path = sys.argv[1], sys.argv[2]
audio, sr = sf.read(wav_path, dtype="float32")
if audio.ndim > 1:
    audio = np.mean(audio, axis=1)
if sr != 16000:
    new_len = max(1, int(round(len(audio) * 16000.0 / float(sr))))
    audio = np.interp(np.linspace(0, len(audio) - 1, new_len), np.arange(len(audio)), audio).astype(np.float32)
    sr = 16000

# Compute 80-bin log-mel filterbank features (25ms window, 10ms hop, true Mel scale) for WeSpeaker ResNet34
frame_len, hop = 400, 160
if len(audio) < frame_len:
    audio = np.pad(audio, (0, frame_len - len(audio)))
num_frames = 1 + (len(audio) - frame_len) // hop
frames = np.stack([audio[i * hop : i * hop + frame_len] * np.hamming(frame_len) for i in range(num_frames)])
mag = np.abs(np.fft.rfft(frames, n=512)) ** 2
low_mel = 2595.0 * np.log10(1.0 + 20.0 / 700.0)
high_mel = 2595.0 * np.log10(1.0 + 7600.0 / 700.0)
mel_pts = np.linspace(low_mel, high_mel, 82)
hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
f_pts = np.floor((512 + 1) * hz_pts / 16000.0).astype(int)
mel_fb = np.zeros((80, 257), dtype=np.float32)
for m in range(80):
    l, c, r = int(f_pts[m]), int(f_pts[m + 1]), int(f_pts[m + 2])
    if c > l:
        mel_fb[m, l:c] = np.linspace(0, 1, c - l, endpoint=False)
    if r > c:
        mel_fb[m, c:r] = np.linspace(1, 0, r - c, endpoint=False)
    if c < 257:
        mel_fb[m, c] = 1.0
feats = np.log(np.maximum(mag @ mel_fb.T, 1e-6)).astype(np.float32)
feats = feats - feats.mean(axis=0, keepdims=True)

sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
in_name = sess.get_inputs()[0].name
t0 = time.perf_counter()
emb = sess.run(None, {in_name: feats[None, :, :]})[0][0]
norm = float(np.linalg.norm(emb))
if norm > 0:
    emb = emb / norm
lat_ms = (time.perf_counter() - t0) * 1000.0
rss_mib = round(psutil.Process().memory_info().rss / (1024 ** 2), 1)
print(json.dumps({
    "dim": int(len(emb)),
    "embedding": [round(float(v), 6) for v in emb],
    "latency_ms": round(lat_ms, 2),
    "peak_rss_mib": rss_mib,
}))
"""


@dataclass(frozen=True)
class SpeakerMatchResult:
    speaker_id: str  # user_id or "unknown"
    status: str      # matched | uncertain | unknown
    similarity: float
    is_authentication: bool  # Always False!
    latency_ms: float
    peak_rss_mib: float


class SpeakerIdentificationService:
    """Enrolls & matches speaker embeddings persisted in encrypted BiometricVault (never auth)."""

    def __init__(
        self,
        vault: Optional[BiometricVault] = None,
        worker_python: Optional[str] = None,
        model_path: Optional[str] = None,
        match_threshold: float = 0.55,
        uncertain_threshold: float = 0.40,
    ) -> None:
        rp = get_runtime_paths()
        self.worker_python = worker_python or rp.get("voice_python")
        self.model_path = model_path or rp.get("wespeaker_onnx")
        self.match_threshold = match_threshold
        self.uncertain_threshold = uncertain_threshold
        self._owns_vault = vault is None
        self.vault = vault if vault is not None else BiometricVault(":memory:")

    def close(self) -> None:
        if self._owns_vault:
            self.vault.close()

    def extract_embedding(self, wav_path: str) -> tuple[List[float], float, float]:
        if not os.path.isfile(wav_path):
            raise FileNotFoundError(f"Audio file not found: {wav_path}")
        if not os.path.isfile(self.worker_python):
            raise FileNotFoundError(f"Voice worker Python missing: {self.worker_python}")
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(f"WeSpeaker ONNX model missing: {self.model_path}")
        proc = subprocess.run(
            [self.worker_python, "-c", _SPEAKER_EMB_WORKER, self.model_path, wav_path],
            capture_output=True,
            text=True,
            timeout=30.0,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"WeSpeaker worker failed: {proc.stderr.strip()}")
        d = json.loads(proc.stdout.strip().splitlines()[-1])
        return [float(v) for v in d["embedding"]], float(d["latency_ms"]), float(d["peak_rss_mib"])

    def enroll_speaker(
        self,
        user_id: str,
        wav_path: str,
        explicit_consent: bool,
        actor_user_id: Optional[str] = None,
        actor_is_admin: bool = False,
    ) -> int:
        if not explicit_consent:
            raise PermissionError("Explicit enrollment consent required for speaker profile")
        emb, _, _ = self.extract_embedding(wav_path)
        self.vault.enroll(
            user_id=user_id,
            embedding=emb,
            explicit_consent=explicit_consent,
            modality="speaker",
            actor_user_id=actor_user_id,
            actor_is_admin=actor_is_admin,
        )
        return int(len(emb))

    def list_enrolled_speakers(self) -> List[str]:
        return self.vault.list_enrolled_user_ids(modality="speaker")

    def revoke_speaker(
        self,
        user_id: str,
        actor_user_id: Optional[str] = None,
        actor_is_admin: bool = False,
    ) -> bool:
        return self.vault.revoke_and_delete(
            user_id=user_id,
            modality="speaker",
            actor_user_id=actor_user_id,
            actor_is_admin=actor_is_admin,
        )

    def identify_speaker(self, wav_path: str) -> SpeakerMatchResult:
        emb, lat_ms, rss_mib = self.extract_embedding(wav_path)
        profiles: Dict[str, List[float]] = self.vault.get_all_active_templates(modality="speaker")
        if not profiles:
            return SpeakerMatchResult("unknown", "unknown", 0.0, False, lat_ms, rss_mib)

        best_id, best_score = "unknown", -1.0
        for uid, ref in profiles.items():
            score = float(sum(a * b for a, b in zip(emb, ref)))
            if score > best_score:
                best_score = score
                best_id = uid

        if best_score >= self.match_threshold:
            return SpeakerMatchResult(best_id, "matched", round(best_score, 4), False, lat_ms, rss_mib)
        if best_score >= self.uncertain_threshold:
            return SpeakerMatchResult("unknown", "uncertain", round(best_score, 4), False, lat_ms, rss_mib)
        return SpeakerMatchResult("unknown", "unknown", round(best_score, 4), False, lat_ms, rss_mib)
