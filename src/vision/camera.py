"""Real CameraService with persistent capture worker, stderr drain, EOF monitoring & verified shutdown."""

from __future__ import annotations

import base64
import collections
import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Deque, List, Optional, Tuple

from src.config.runtime_paths import get_runtime_paths


class CameraState(str, Enum):
    OFF = "OFF"
    STARTING = "STARTING"
    ACTIVE = "ACTIVE"
    STOPPING = "STOPPING"
    ERROR = "ERROR"


@dataclass(frozen=True)
class CapturedFrame:
    seq: int
    timestamp: float
    shape: Tuple[int, int, int]
    jpeg_bytes: bytes


@dataclass(frozen=True)
class CameraStatus:
    state: CameraState
    active: bool
    camera_index: int
    width: int
    height: int
    target_fps: float
    frames_captured: int = 0
    dropped_frames: int = 0
    worker_pid: Optional[int] = None
    owner_user_id: Optional[str] = None
    last_frame_ts: Optional[float] = None
    last_error: Optional[str] = None


_CAM_DISCOVER_CODE = r"""
import json, cv2
backends = [
    ("DSHOW", getattr(cv2, "CAP_DSHOW", 700)),
    ("MSMF", getattr(cv2, "CAP_MSMF", 1400)),
    ("ANY", getattr(cv2, "CAP_ANY", 0)),
]
found = []
diagnostics = {}
for idx in range(4):
    idx_diag = {}
    idx_ok = False
    for bname, bflag in backends:
        cap = None
        opened = False
        frame_ok = False
        try:
            cap = cv2.VideoCapture(idx) if bflag == 0 else cv2.VideoCapture(idx, bflag)
            opened = bool(cap.isOpened())
            if opened:
                for _ in range(3):
                    ok, frame = cap.read()
                    if ok and frame is not None and getattr(frame, "size", 0) > 0:
                        frame_ok = True
                        break
        except Exception as exc:
            idx_diag[bname] = {"opened": opened, "frame_ok": False, "error": str(exc)}
        else:
            idx_diag[bname] = {"opened": opened, "frame_ok": frame_ok}
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
        if frame_ok:
            idx_ok = True
            break
    diagnostics[str(idx)] = idx_diag
    if idx_ok:
        found.append(idx)
print(json.dumps({"cameras": found, "diagnostics": diagnostics}))
"""

_PERSISTENT_CAM_WORKER = r"""
import base64, json, os, sys, threading, time
import cv2

idx = int(sys.argv[1])
req_w = int(sys.argv[2])
req_h = int(sys.argv[3])
fps = float(sys.argv[4])
interval = 1.0 / max(0.5, min(15.0, fps))

stop_ev = threading.Event()

def _stdin_watch():
    try:
        for line in sys.stdin:
            if line.strip().upper() == "STOP":
                stop_ev.set()
                break
    except Exception:
        pass
    stop_ev.set()

t = threading.Thread(target=_stdin_watch, daemon=True)
t.start()

backends = [
    ("DSHOW", getattr(cv2, "CAP_DSHOW", 700)),
    ("MSMF", getattr(cv2, "CAP_MSMF", 1400)),
    ("ANY", getattr(cv2, "CAP_ANY", 0)),
]
cap = None
frame = None
selected_backend = None
diag = {}

for bname, bflag in backends:
    cand = None
    opened = False
    try:
        cand = cv2.VideoCapture(idx) if bflag == 0 else cv2.VideoCapture(idx, bflag)
        opened = bool(cand.isOpened())
        if not opened:
            diag[bname] = "open=False"
            continue
        cand.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
        cand.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
        got_frame = False
        for _ in range(5):
            ok, frm = cand.read()
            if ok and frm is not None and getattr(frm, "size", 0) > 0:
                frame = frm
                got_frame = True
                break
            stop_ev.wait(0.05)
        if got_frame:
            cap = cand
            selected_backend = bname
            cand = None
            break
        diag[bname] = "open=True, initial_frame_read=False"
    except Exception as exc:
        diag[bname] = f"open={opened}, error={exc}"
    finally:
        if cand is not None:
            try:
                cand.release()
            except Exception:
                pass

if cap is None or frame is None:
    print(json.dumps({
        "event": "error",
        "error": f"Camera index {idx} failed initial frame acquisition across all backends: {json.dumps(diag)}",
        "diagnostics": diag,
    }), flush=True)
    sys.exit(3)

h, w = frame.shape[:2]
print(json.dumps({"event": "ready", "pid": os.getpid(), "width": int(w), "height": int(h)}), flush=True)

seq = 0
consecutive_failures = 0
try:
    while not stop_ev.is_set():
        loop_t0 = time.perf_counter()
        if seq > 0:
            ok, frame = cap.read()
        if not ok or frame is None:
            consecutive_failures += 1
            if consecutive_failures >= 5:
                print(json.dumps({"event": "error", "error": f"Camera index {idx} disconnected or read failed repeatedly"}), flush=True)
                break
            time.sleep(0.05)
            continue
        consecutive_failures = 0
        seq += 1
        enc_ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if enc_ok:
            payload = base64.b64encode(buf.tobytes()).decode("ascii")
            print(json.dumps({
                "event": "frame",
                "seq": seq,
                "ts": time.time(),
                "shape": [int(v) for v in frame.shape],
                "jpeg_b64": payload,
            }), flush=True)
        elapsed = time.perf_counter() - loop_t0
        remain = interval - elapsed
        if remain > 0:
            stop_ev.wait(remain)
finally:
    cap.release()
    print(json.dumps({"event": "stopped", "pid": os.getpid()}), flush=True)
"""


class CameraService:
    """Concurrency-safe persistent camera manager (OFF by default; truthful worker-exit monitoring)."""

    def __init__(
        self,
        worker_python: Optional[str] = None,
        max_queue_size: int = 2,
        popen_factory: Optional[Any] = None,
    ) -> None:
        self.worker_python = worker_python or get_runtime_paths().get("vision_python")
        self._popen_factory = popen_factory or subprocess.Popen
        self._lock = threading.RLock()
        self._state: CameraState = CameraState.OFF
        self._generation_id: int = 0
        self._camera_index: int = 0
        self._width: int = 640
        self._height: int = 480
        self._target_fps: float = 2.0
        self._owner_user_id: Optional[str] = None
        self._last_error: Optional[str] = None
        self._frames_captured: int = 0
        self._dropped_frames: int = 0
        self._last_frame_ts: Optional[float] = None
        self._max_queue_size = max(1, max_queue_size)
        self._frame_queue: Deque[CapturedFrame] = collections.deque(maxlen=self._max_queue_size)
        self._stderr_tail: Deque[str] = collections.deque(maxlen=20)
        self._proc: Optional[Any] = None
        self._popen_in_flight: bool = False
        self._cleanup_in_flight: bool = False
        self._cleanup_done_ev = threading.Event()
        self._cleanup_done_ev.set()
        self._on_cleanup_wait_ev: Optional[threading.Event] = None
        self._on_join_phase_ev: Optional[threading.Event] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._ready_event = threading.Event()
        self._ready_event.set()

    def _has_unresolved_worker_locked(self) -> bool:
        return (
            self._proc is not None
            or (self._reader_thread is not None and self._reader_thread.is_alive())
            or (self._stderr_thread is not None and self._stderr_thread.is_alive())
        )

    def _reconcile_worker_liveness(self, timeout_s: float = 2.0) -> None:
        """Two-phase liveness reconciliation: detect under lock, join/close outside lock, commit under lock."""
        wait_ev: Optional[threading.Event] = None
        proc = None
        reader = None
        err_t = None
        cleanup_ev: Optional[threading.Event] = None

        with self._lock:
            if self._cleanup_in_flight:
                wait_ev = self._cleanup_done_ev
            else:
                dead_while_active = (
                    self._state == CameraState.ACTIVE
                    or (self._state == CameraState.STARTING and not self._popen_in_flight)
                ) and (self._proc is None or self._proc.poll() is not None)
                unresolved_dead_error = (
                    self._state == CameraState.ERROR
                    and not self._popen_in_flight
                    and self._has_unresolved_worker_locked()
                    and (self._proc is None or self._proc.poll() is not None)
                )
                if not (dead_while_active or unresolved_dead_error):
                    return
                if dead_while_active:
                    rc = self._proc.poll() if self._proc is not None else None
                    tail = " | ".join(self._stderr_tail).strip()
                    if not self._last_error:
                        self._last_error = tail or f"Camera worker exited unexpectedly (code={rc})"
                    self._state = CameraState.ERROR
                    self._frame_queue.clear()
                proc = self._proc
                reader = self._reader_thread
                err_t = self._stderr_thread
                if proc is None and reader is None and err_t is None:
                    return
                self._cleanup_in_flight = True
                cleanup_ev = threading.Event()
                self._cleanup_done_ev = cleanup_ev

        if wait_ev is not None:
            with self._lock:
                if self._on_cleanup_wait_ev is not None:
                    self._on_cleanup_wait_ev.set()
            wait_ev.wait(timeout=timeout_s)
            return

        cleanup_err = self._terminate_proc_outside_lock(
            proc,
            reader=reader,
            stderr_t=err_t,
            timeout_s=timeout_s,
            on_join_phase_ev=self._on_join_phase_ev,
        )

        with self._lock:
            still_alive = (
                (proc is not None and proc.poll() is None)
                or (reader is not None and reader.is_alive())
                or (err_t is not None and err_t.is_alive())
            )
            if cleanup_err or still_alive:
                self._state = CameraState.ERROR
                err_msg = cleanup_err or "Dead worker cleanup incomplete: thread or process still active"
                if self._last_error and err_msg not in self._last_error:
                    self._last_error = f"{self._last_error}; {err_msg}"
                elif not self._last_error:
                    self._last_error = err_msg
            else:
                if self._proc is proc:
                    self._proc = None
                if self._reader_thread is reader:
                    self._reader_thread = None
                if self._stderr_thread is err_t:
                    self._stderr_thread = None
            self._cleanup_in_flight = False
            if cleanup_ev is not None:
                cleanup_ev.set()

    @property
    def is_active(self) -> bool:
        self._reconcile_worker_liveness()
        with self._lock:
            return self._state == CameraState.ACTIVE

    @property
    def state(self) -> CameraState:
        self._reconcile_worker_liveness()
        with self._lock:
            return self._state

    def _get_status_snapshot_locked(self) -> CameraStatus:
        pid = self._proc.pid if (self._proc is not None and self._proc.poll() is None) else None
        return CameraStatus(
            state=self._state,
            active=(self._state == CameraState.ACTIVE),
            camera_index=self._camera_index,
            width=self._width,
            height=self._height,
            target_fps=self._target_fps,
            frames_captured=self._frames_captured,
            dropped_frames=self._dropped_frames,
            worker_pid=pid,
            owner_user_id=self._owner_user_id,
            last_frame_ts=self._last_frame_ts,
            last_error=self._last_error,
        )

    def get_status(self) -> CameraStatus:
        self._reconcile_worker_liveness()
        with self._lock:
            return self._get_status_snapshot_locked()

    def diagnose_cameras(self) -> Dict[str, Any]:
        if not os.path.isfile(self.worker_python):
            raise FileNotFoundError(f"Configured vision_python missing: {self.worker_python}")
        p = subprocess.run(
            [self.worker_python, "-c", _CAM_DISCOVER_CODE],
            capture_output=True,
            text=True,
            timeout=20.0,
        )
        if p.returncode != 0 or not p.stdout.strip():
            return {"cameras": [], "diagnostics": {}, "error": (p.stderr or "").strip() or f"returncode={p.returncode}"}
        try:
            data = json.loads(p.stdout.strip().splitlines()[-1])
        except json.JSONDecodeError as exc:
            return {"cameras": [], "diagnostics": {}, "error": f"Invalid discovery JSON: {exc}"}
        return {
            "cameras": list(data.get("cameras", [])),
            "diagnostics": dict(data.get("diagnostics", {})),
            "error": data.get("error"),
        }

    def discover_cameras(self) -> List[int]:
        return list(self.diagnose_cameras().get("cameras", []))

    def _stderr_drain_loop(self, proc: subprocess.Popen[str]) -> None:
        if proc.stderr is None:
            return
        try:
            for line in proc.stderr:
                txt = line.strip()
                if txt:
                    with self._lock:
                        if self._proc is proc:
                            self._stderr_tail.append(txt[:200])
        except Exception:
            pass

    def _reader_loop(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        saw_stopped = False
        try:
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                ev = msg.get("event")
                if ev == "ready":
                    with self._lock:
                        if self._proc is proc and self._state == CameraState.STARTING:
                            self._width = int(msg.get("width", self._width))
                            self._height = int(msg.get("height", self._height))
                            self._state = CameraState.ACTIVE
                            self._last_error = None
                    self._ready_event.set()
                elif ev == "frame":
                    try:
                        jpg = base64.b64decode(msg["jpeg_b64"])
                        shp = tuple(int(v) for v in msg["shape"])
                        cf = CapturedFrame(
                            seq=int(msg["seq"]),
                            timestamp=float(msg["ts"]),
                            shape=(shp[0], shp[1], shp[2] if len(shp) > 2 else 3),
                            jpeg_bytes=jpg,
                        )
                    except Exception:
                        continue
                    with self._lock:
                        if self._proc is proc and self._state in (CameraState.ACTIVE, CameraState.STARTING):
                            if len(self._frame_queue) >= self._max_queue_size:
                                self._dropped_frames += 1
                            self._frame_queue.append(cf)
                            self._frames_captured += 1
                            self._last_frame_ts = cf.timestamp
                elif ev == "error":
                    with self._lock:
                        if self._proc is proc:
                            self._last_error = str(msg.get("error", "Camera worker error"))
                            if self._state != CameraState.STOPPING:
                                self._state = CameraState.ERROR
                            self._frame_queue.clear()
                    self._ready_event.set()
                elif ev == "stopped":
                    saw_stopped = True
                    break
        finally:
            with self._lock:
                if self._proc is proc and self._state in (CameraState.ACTIVE, CameraState.STARTING):
                    if not saw_stopped or self._state == CameraState.STARTING:
                        tail = " | ".join(self._stderr_tail).strip()
                        if not self._last_error:
                            self._last_error = tail or "Camera worker terminated unexpectedly (EOF)"
                        self._state = CameraState.ERROR
                    else:
                        self._state = CameraState.OFF
                    self._frame_queue.clear()
            self._ready_event.set()

    def enable_camera(
        self,
        explicit_user_enable: bool,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        target_fps: float = 2.0,
        owner_user_id: Optional[str] = None,
        actor_is_admin: bool = False,
        startup_timeout_s: float = 10.0,
    ) -> CameraStatus:
        if not explicit_user_enable:
            raise PermissionError("Camera cannot be enabled without explicit user activation")
        if not os.path.isfile(self.worker_python):
            raise FileNotFoundError(f"Configured vision_python missing: {self.worker_python}")

        overall_deadline = time.perf_counter() + max(0.2, startup_timeout_s)
        while True:
            need_shutdown = False
            wait_ev: Optional[threading.Event] = None
            self._reconcile_worker_liveness()
            with self._lock:
                if self._cleanup_in_flight:
                    wait_ev = self._cleanup_done_ev
                elif self._state == CameraState.STARTING or self._state == CameraState.STOPPING:
                    if (
                        self._state == CameraState.STARTING
                        and self._owner_user_id
                        and owner_user_id
                        and self._owner_user_id != owner_user_id
                        and not actor_is_admin
                    ):
                        raise PermissionError(f"Camera is currently starting under user '{self._owner_user_id}'")
                    wait_ev = self._ready_event
                elif self._state == CameraState.ERROR and self._has_unresolved_worker_locked():
                    raise RuntimeError(
                        f"Previous camera worker cleanup unresolved ({self._last_error or 'cleanup error'}); restart blocked"
                    )
                elif self._state == CameraState.ACTIVE and self._proc is not None and self._proc.poll() is None:
                    if (
                        self._owner_user_id
                        and owner_user_id
                        and self._owner_user_id != owner_user_id
                        and not actor_is_admin
                    ):
                        raise PermissionError(f"Camera is currently active under user '{self._owner_user_id}'")
                    if self._camera_index == camera_index:
                        return self.get_status()
                    need_shutdown = True
                elif self._proc is not None:
                    need_shutdown = True
                else:
                    self._generation_id += 1
                    my_gen = self._generation_id
                    self._state = CameraState.STARTING
                    self._popen_in_flight = True
                    self._camera_index = camera_index
                    self._width = width
                    self._height = height
                    self._target_fps = max(0.5, min(10.0, target_fps))
                    self._owner_user_id = owner_user_id
                    self._last_error = None
                    self._frames_captured = 0
                    self._dropped_frames = 0
                    self._last_frame_ts = None
                    self._frame_queue.clear()
                    self._stderr_tail.clear()
                    self._ready_event = threading.Event()
                    break

            rem = overall_deadline - time.perf_counter()
            if rem <= 0:
                with self._lock:
                    return self._get_status_snapshot_locked()
            if wait_ev is not None:
                with self._lock:
                    if self._cleanup_in_flight and self._on_cleanup_wait_ev is not None:
                        self._on_cleanup_wait_ev.set()
                if not wait_ev.wait(timeout=rem):
                    raise TimeoutError(f"Timed out waiting for camera state transition ({startup_timeout_s}s)")
                continue
            if need_shutdown:
                self.immediate_shutdown(
                    actor_user_id=owner_user_id,
                    actor_is_admin=actor_is_admin,
                    timeout_s=max(0.5, rem),
                )

        try:
            proc = self._popen_factory(
                [
                    self.worker_python,
                    "-c",
                    _PERSISTENT_CAM_WORKER,
                    str(camera_index),
                    str(width),
                    str(height),
                    str(max(0.5, min(10.0, target_fps))),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except Exception as exc:
            with self._lock:
                self._popen_in_flight = False
                if self._generation_id == my_gen:
                    self._state = CameraState.ERROR
                    self._last_error = f"Failed to launch camera worker: {exc}"
                    self._owner_user_id = None
                    self._proc = None
                self._ready_event.set()
            raise

        with self._lock:
            self._popen_in_flight = False
            cancelled = self._generation_id != my_gen or self._state != CameraState.STARTING
            if not cancelled:
                self._proc = proc
                t_out = threading.Thread(target=self._reader_loop, args=(proc,), daemon=True, name="CameraReader")
                t_err = threading.Thread(target=self._stderr_drain_loop, args=(proc,), daemon=True, name="CameraStderr")
                self._reader_thread = t_out
                self._stderr_thread = t_err
                t_out.start()
                t_err.start()

        if cancelled:
            cleanup_err = self._terminate_proc_outside_lock(proc, timeout_s=2.0)
            with self._lock:
                if cleanup_err:
                    self._state = CameraState.ERROR
                    self._last_error = cleanup_err
                elif self._state == CameraState.STOPPING:
                    self._state = CameraState.OFF
                    self._owner_user_id = None
                self._ready_event.set()
                return self.get_status()

        rem = max(0.05, overall_deadline - time.perf_counter())
        if not self._ready_event.wait(timeout=rem):
            self.immediate_shutdown(actor_is_admin=True)
            with self._lock:
                if self._state != CameraState.ERROR:
                    self._state = CameraState.ERROR
                    self._last_error = f"Camera index {camera_index} startup timed out after {startup_timeout_s}s"
                self._ready_event.set()
            return self.get_status()

        self._reconcile_worker_liveness()
        return self.get_status()

    @staticmethod
    def _close_stream_if_open(stream: Any, ignore_broken_pipe: bool = False) -> Optional[str]:
        if stream is None:
            return None
        close_fn = getattr(stream, "close", None)
        if not callable(close_fn):
            return None
        try:
            if getattr(stream, "closed", False):
                return None
            close_fn()
            return None
        except Exception as exc:
            if ignore_broken_pipe and (isinstance(exc, BrokenPipeError) or getattr(exc, "errno", None) in (22, 32)):
                return None
            return str(exc)

    @classmethod
    def _terminate_proc_outside_lock(
        cls,
        proc: Any,
        reader: Optional[threading.Thread] = None,
        stderr_t: Optional[threading.Thread] = None,
        timeout_s: float = 2.0,
        on_join_phase_ev: Optional[threading.Event] = None,
    ) -> Optional[str]:
        if proc is None:
            return None
        errs: List[str] = []
        try:
            stdin = getattr(proc, "stdin", None)
            if stdin is not None and not getattr(stdin, "closed", False):
                stdin.write("STOP\n")
                stdin.flush()
        except Exception:
            pass
        try:
            proc.wait(timeout=max(0.2, timeout_s * 0.5))
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=max(0.2, timeout_s * 0.3))
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=max(0.2, timeout_s * 0.2))
                except Exception as exc:
                    errs.append(f"kill/wait failed: {exc}")

        if proc.poll() is None:
            errs.append("Emergency shutdown failed: camera worker still active")
            return "; ".join(errs)

        if on_join_phase_ev is not None:
            on_join_phase_ev.set()

        if reader is not None and reader.is_alive():
            reader.join(timeout=1.5)
        if stderr_t is not None and stderr_t.is_alive():
            stderr_t.join(timeout=0.5)

        if (reader is not None and reader.is_alive()) or (stderr_t is not None and stderr_t.is_alive()):
            errs.append("Emergency shutdown failed: reader or stderr thread still alive")
            return "; ".join(errs)

        for name in ("stdin", "stdout", "stderr"):
            cerr = cls._close_stream_if_open(getattr(proc, name, None), ignore_broken_pipe=(name == "stdin"))
            if cerr:
                errs.append(f"{name}.close: {cerr}")
        return "; ".join(errs) if errs else None

    def get_latest_frame(self, authorized: bool = True, max_wait_s: float = 1.5) -> Optional[CapturedFrame]:
        if not authorized:
            raise PermissionError("Unauthorized frame access")
        deadline = time.perf_counter() + max_wait_s
        while True:
            self._reconcile_worker_liveness()
            with self._lock:
                if self._state != CameraState.ACTIVE:
                    raise PermissionError("Camera is OFF or unavailable; cannot access frames")
                if self._frame_queue:
                    return self._frame_queue[-1]
            if time.perf_counter() >= deadline:
                return None
            time.sleep(0.03)

    def capture_frame(self, out_path: str, authorized: bool = True, max_wait_s: float = 2.0) -> bool:
        if not authorized:
            raise PermissionError("Unauthorized frame capture")
        self._reconcile_worker_liveness()
        with self._lock:
            if self._state != CameraState.ACTIVE:
                if self._state == CameraState.ERROR:
                    return False
                raise PermissionError("Camera is OFF; enable explicitly before capturing frames")
        frame = self.get_latest_frame(authorized=True, max_wait_s=max_wait_s)
        if frame is None:
            with self._lock:
                if not self._last_error:
                    self._last_error = "Timed out waiting for frame from camera worker"
            return False
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(frame.jpeg_bytes)
        return True

    def immediate_shutdown(
        self,
        actor_user_id: Optional[str] = None,
        actor_is_admin: bool = False,
        timeout_s: float = 3.0,
    ) -> CameraStatus:
        wait_cleanup_ev: Optional[threading.Event] = None
        with self._lock:
            if self._cleanup_in_flight:
                wait_cleanup_ev = self._cleanup_done_ev
        if wait_cleanup_ev is not None:
            wait_cleanup_ev.wait(timeout=timeout_s)

        with self._lock:
            if (
                actor_user_id is not None
                and self._state in (CameraState.ACTIVE, CameraState.STARTING)
                and self._owner_user_id is not None
                and self._owner_user_id != actor_user_id
                and not actor_is_admin
            ):
                raise PermissionError(f"Only camera owner '{self._owner_user_id}' or admin can shut down active camera")

            if self._cleanup_in_flight:
                self._state = CameraState.ERROR
                self._last_error = "Camera shutdown waiting on dead-worker cleanup; not restart-ready"
                return self._get_status_snapshot_locked()

            if self._state == CameraState.OFF and not self._popen_in_flight and not self._has_unresolved_worker_locked():
                self._frame_queue.clear()
                self._owner_user_id = None
                return self.get_status()
            self._generation_id += 1
            self._state = CameraState.STOPPING
            popen_busy = self._popen_in_flight
            wait_ev = self._ready_event
            proc = self._proc
            reader = self._reader_thread
            err_t = self._stderr_thread
            self._frame_queue.clear()

        if popen_busy:
            wait_ev.wait(timeout=timeout_s)
            with self._lock:
                if self._popen_in_flight:
                    self._last_error = "Camera shutdown waiting on Popen; not restart-ready"
                    return self.get_status()
                proc = self._proc
                reader = self._reader_thread
                err_t = self._stderr_thread

        cleanup_err = self._terminate_proc_outside_lock(
            proc,
            reader=reader,
            stderr_t=err_t,
            timeout_s=timeout_s,
            on_join_phase_ev=self._on_join_phase_ev,
        )

        with self._lock:
            worker_still_running = proc is not None and proc.poll() is None
            thread_still_alive = (reader is not None and reader.is_alive()) or (err_t is not None and err_t.is_alive())
            if worker_still_running or thread_still_alive or cleanup_err:
                self._state = CameraState.ERROR
                self._last_error = cleanup_err or "Emergency shutdown failed: camera worker still active"
                return self.get_status()

            if self._proc is proc:
                self._proc = None
            if self._reader_thread is reader:
                self._reader_thread = None
            if self._stderr_thread is err_t:
                self._stderr_thread = None
            self._frame_queue.clear()
            self._owner_user_id = None
            self._state = CameraState.OFF
            self._last_error = None
            return self._get_status_snapshot_locked()
