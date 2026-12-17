"""Silero VAD v5 service (64-sample context prefix + 512-sample chunks at 16 kHz)."""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

from src.config.runtime_paths import get_runtime_paths

_VAD_WORKER_CODE = r"""
import json, sys, time
import numpy as np, onnxruntime as ort, psutil, soundfile as sf

model_path, wav_path, threshold = sys.argv[1], sys.argv[2], float(sys.argv[3])
audio, sr = sf.read(wav_path, dtype="float32")
if audio.ndim > 1:
    audio = np.mean(audio, axis=1)
if sr != 16000:
    raise ValueError(f"Expected 16000 Hz audio, got {sr}")

x = np.asarray(audio, dtype=np.float32).flatten()
peak = float(np.max(np.abs(x))) if len(x) > 0 else 0.0
if 0.0 < peak < 0.2:
    x = x * (0.5 / peak)

rem = len(x) % 512
if rem != 0:
    x = np.concatenate([x, np.zeros(512 - rem, dtype=np.float32)])

sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
state = np.zeros((2, 1, 128), dtype=np.float32)
ctx = np.zeros(64, dtype=np.float32)
sr_arr = np.array(16000, dtype=np.int64)

t0 = time.perf_counter()
probs = []
for i in range(0, len(x), 512):
    chunk = x[i : i + 512]
    inp = np.concatenate([ctx, chunk])[None, :]
    out, state = sess.run(None, {"input": inp, "state": state, "sr": sr_arr})
    probs.append(float(out[0, 0]))
    ctx = chunk[-64:]
elapsed_ms = (time.perf_counter() - t0) * 1000.0
speech_idxs = [idx for idx, p in enumerate(probs) if p >= threshold]
rss_mib = round(psutil.Process().memory_info().rss / (1024 ** 2), 1)
print(json.dumps({
    "num_chunks": len(probs),
    "max_prob": round(max(probs), 5) if probs else 0.0,
    "speech_chunks": len(speech_idxs),
    "first_speech_sample": (speech_idxs[0] * 512) if speech_idxs else None,
    "last_speech_sample": min(len(audio), (speech_idxs[-1] + 1) * 512) if speech_idxs else None,
    "latency_ms": round(elapsed_ms, 2),
    "peak_rss_mib": rss_mib,
}))
"""


@dataclass(frozen=True)
class VADResult:
    num_chunks: int
    max_prob: float
    speech_chunks: int
    speech_detected: bool
    speech_span_samples: Tuple[int, int] | None
    latency_ms: float
    peak_rss_mib: float


class VoiceActivityService:
    """Runs Silero VAD v5 in an isolated ONNXRuntime worker."""

    def __init__(
        self,
        worker_python: Optional[str] = None,
        model_path: Optional[str] = None,
        threshold: float = 0.5,
        timeout_s: float = 20.0,
    ) -> None:
        rp = get_runtime_paths()
        self.worker_python = worker_python or rp.get("voice_python")
        self.model_path = model_path or rp.get("silero_vad_onnx")
        self.threshold = threshold
        self.timeout_s = timeout_s

    def detect_speech(self, wav_path: str) -> VADResult:
        if not os.path.isfile(wav_path):
            raise FileNotFoundError(f"Audio file not found: {wav_path}")
        if not os.path.isfile(self.worker_python):
            raise FileNotFoundError(f"Voice worker Python missing: {self.worker_python}")
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(f"Silero VAD model missing: {self.model_path}")

        proc = subprocess.run(
            [self.worker_python, "-c", _VAD_WORKER_CODE, self.model_path, wav_path, str(self.threshold)],
            capture_output=True,
            text=True,
            timeout=self.timeout_s,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Silero VAD worker failed: {proc.stderr.strip()}")
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        span = None
        if data["first_speech_sample"] is not None and data["last_speech_sample"] is not None:
            span = (int(data["first_speech_sample"]), int(data["last_speech_sample"]))
        return VADResult(
            num_chunks=int(data["num_chunks"]),
            max_prob=float(data["max_prob"]),
            speech_chunks=int(data["speech_chunks"]),
            speech_detected=int(data["speech_chunks"]) > 0,
            speech_span_samples=span,
            latency_ms=float(data["latency_ms"]),
            peak_rss_mib=float(data["peak_rss_mib"]),
        )
