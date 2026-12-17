"""Production local inference adapter for llama-server.exe with ResourceGuard lifecycle."""

from __future__ import annotations

import json
import logging
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional

from src.brain.model_registry import ModelSpec
from src.brain.resource_guard import ResourceGuard

logger = logging.getLogger("tl_ai.local_inference")

DEFAULT_LLAMA_SERVER = r"A:\KAATYA TL BROS\TL AI SYSTEM\_stage03b\bin\llama_cpp\llama-server.exe"


class LocalInferenceError(RuntimeError):
    """Raised when local llama-server startup, health check, or inference fails."""


@dataclass(frozen=True)
class LocalInferenceResult:
    model_id: str
    text: str
    latency_s: float
    measured_rss_mib: float
    tokens_per_sec: float


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LlamaServerAdapter:
    """Manages ephemeral llama-server.exe load -> health -> chat completion -> unload."""

    def __init__(
        self,
        resource_guard: ResourceGuard,
        server_exe: str = DEFAULT_LLAMA_SERVER,
        threads: int = 3,
        context_tokens: int = 2048,
        startup_timeout_s: float = 35.0,
        request_timeout_s: float = 60.0,
    ) -> None:
        self.resource_guard = resource_guard
        self.server_exe = server_exe
        self.threads = threads
        self.context_tokens = context_tokens
        self.startup_timeout_s = startup_timeout_s
        self.request_timeout_s = request_timeout_s

    def generate_chat(
        self,
        spec: ModelSpec,
        messages: List[Dict[str, str]],
        max_tokens: int = 160,
        temperature: float = 0.2,
        available_override_gib: Optional[float] = None,
        reservation_held: bool = False,
    ) -> LocalInferenceResult:
        if not os.path.isfile(self.server_exe):
            raise LocalInferenceError(f"llama-server.exe not found at {self.server_exe}")
        if not spec.validate_files_exist():
            raise LocalInferenceError(f"Model file missing for {spec.model_id}: {spec.path}")

        is_primary = spec.role.value in ("primary_router_llm", "gated_reasoning_llm")
        exclusive = spec.role.value == "vision_language"

        if not reservation_held:
            self.resource_guard.begin_load(
                spec.model_id,
                spec.estimated_rss_mib,
                is_primary_llm=is_primary,
                exclusive_heavy=exclusive,
                safety_margin_gib=spec.safety_margin_gib,
                available_override_gib=available_override_gib,
            )

        port = _find_free_port()
        cmd = [
            self.server_exe,
            "-m", spec.path,
            "-t", str(self.threads),
            "-c", str(self.context_tokens),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--jinja",
        ]
        if "qwen3" in spec.filename.lower():
            cmd.extend(["--reasoning-budget", "0"])

        proc: Optional[subprocess.Popen[bytes]] = None
        t_start = time.perf_counter()
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            deadline = time.perf_counter() + self.startup_timeout_s
            ready = False
            while time.perf_counter() < deadline:
                if proc.poll() is not None:
                    raise LocalInferenceError(f"llama-server exited early with code {proc.returncode}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                        if r.status == 200:
                            ready = True
                            break
                except Exception:
                    time.sleep(0.35)

            if not ready:
                raise LocalInferenceError(f"llama-server failed to become ready within {self.startup_timeout_s}s")

            health = self.resource_guard.check_post_load_health(
                spec.model_id, pid=proc.pid, available_override_gib=available_override_gib
            )
            self.resource_guard.commit_load(spec.model_id, health.measured_rss_mib, is_primary_llm=is_primary)
            if not health.healthy:
                raise LocalInferenceError(health.reason)

            payload = {
                "model": spec.filename,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=self.request_timeout_s) as r:
                raw = json.loads(r.read().decode("utf-8"))

            choices = raw.get("choices") or []
            if not choices:
                raise LocalInferenceError("Malformed llama-server response: missing choices")
            text = (choices[0].get("message") or {}).get("content") or ""
            if not text.strip():
                raise LocalInferenceError("llama-server returned empty content")
            tok_s = float((raw.get("timings") or {}).get("predicted_per_second", 0.0))
            return LocalInferenceResult(
                model_id=spec.model_id,
                text=text.strip(),
                latency_s=round(time.perf_counter() - t_start, 3),
                measured_rss_mib=health.measured_rss_mib,
                tokens_per_sec=round(tok_s, 2),
            )
        except Exception as exc:
            self.resource_guard.abort_load(spec.model_id)
            if isinstance(exc, LocalInferenceError):
                raise
            raise LocalInferenceError(f"{type(exc).__name__}: {exc}") from exc
        finally:
            if proc is not None:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
            self.resource_guard.register_unloaded(spec.model_id)
