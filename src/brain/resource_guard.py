"""Host RAM safety gate, process-wide shared concurrency lock, and post-load health verification."""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass, field
from typing import Dict, Optional

import psutil

logger = logging.getLogger("tl_ai.resource_guard")

BYTES_PER_GIB = 1024 ** 3
BYTES_PER_MIB = 1024 ** 2


def ceil_2dp(value: float) -> float:
    """Round upward to two decimal places safely."""
    return math.ceil(value * 100.0) / 100.0


@dataclass(frozen=True)
class HostMemorySnapshot:
    """Point-in-time Windows host memory reading in binary GiB."""

    total_gib: float
    available_gib: float
    used_percent: float


@dataclass(frozen=True)
class ResourceDecision:
    """Result of evaluating whether a model/worker may be loaded."""

    allowed: bool
    reason: str
    available_before_gib: float
    projected_after_gib: float
    min_reserve_gib: float
    required_preload_gib: float
    requires_unload_of: tuple[str, ...] = ()


@dataclass(frozen=True)
class PostLoadHealth:
    """Result of checking real host RAM after a model process starts."""

    healthy: bool
    available_after_gib: float
    measured_rss_mib: float
    min_reserve_gib: float
    reason: str


@dataclass
class _SharedResourceState:
    """Process-wide shared state across all ResourceGuard instances."""

    lock: threading.RLock = field(default_factory=threading.RLock)
    loading_in_progress: Optional[str] = None
    active_models: Dict[str, float] = field(default_factory=dict)
    active_primary_llm: Optional[str] = None


_SHARED_STATE = _SharedResourceState()


class ResourceGuard:
    """Enforces >= 3.00 GiB host RAM reserve, process-wide load locking, and post-load checks."""

    def __init__(
        self,
        min_available_ram_gib: float = 3.0,
        preload_safety_margin_gib: float = 0.25,
        max_primary_llms: int = 1,
    ) -> None:
        if min_available_ram_gib < 3.0:
            raise ValueError("min_available_ram_gib cannot be lowered below 3.00 GiB safety floor")
        if preload_safety_margin_gib < 0.0:
            raise ValueError("preload_safety_margin_gib must be >= 0.0")
        if max_primary_llms != 1:
            raise ValueError("Policy requires max_primary_llms == 1 on target CPU host")
        self.min_available_ram_gib = float(min_available_ram_gib)
        self.preload_safety_margin_gib = float(preload_safety_margin_gib)
        self.max_primary_llms = max_primary_llms

    @classmethod
    def reset_for_tests(cls, force: bool = False) -> None:
        """Test-only reset. Refuses if models are active/loading unless force=True."""
        with _SHARED_STATE.lock:
            if not force and (_SHARED_STATE.active_models or _SHARED_STATE.loading_in_progress is not None):
                raise RuntimeError(
                    "Refusing reset_for_tests() while models are active or loading in shared state"
                )
            _SHARED_STATE.loading_in_progress = None
            _SHARED_STATE.active_models.clear()
            _SHARED_STATE.active_primary_llm = None

    @staticmethod
    def read_host_memory() -> HostMemorySnapshot:
        vm = psutil.virtual_memory()
        return HostMemorySnapshot(
            total_gib=round(vm.total / BYTES_PER_GIB, 2),
            available_gib=round(vm.available / BYTES_PER_GIB, 2),
            used_percent=round(float(vm.percent), 1),
        )

    @staticmethod
    def compute_required_preload_gib(
        estimated_rss_mib: float,
        min_reserve_gib: float = 3.0,
        safety_margin_gib: float = 0.25,
    ) -> float:
        raw = float(min_reserve_gib) + (float(estimated_rss_mib) / 1024.0) + float(safety_margin_gib)
        return ceil_2dp(raw)

    @property
    def active_models(self) -> Dict[str, float]:
        with _SHARED_STATE.lock:
            return dict(_SHARED_STATE.active_models)

    @property
    def active_primary_llm(self) -> Optional[str]:
        with _SHARED_STATE.lock:
            return _SHARED_STATE.active_primary_llm

    @property
    def loading_in_progress(self) -> Optional[str]:
        with _SHARED_STATE.lock:
            return _SHARED_STATE.loading_in_progress

    def can_load(
        self,
        model_id: str,
        estimated_rss_mib: float,
        is_primary_llm: bool = False,
        exclusive_heavy: bool = False,
        safety_margin_gib: Optional[float] = None,
        available_override_gib: Optional[float] = None,
    ) -> ResourceDecision:
        if not model_id or estimated_rss_mib <= 0:
            raise ValueError("model_id must be non-empty and estimated_rss_mib must be positive")

        margin = self.preload_safety_margin_gib if safety_margin_gib is None else float(safety_margin_gib)
        if margin < 0.0:
            raise ValueError("safety_margin_gib must be >= 0.0")

        with _SHARED_STATE.lock:
            avail_gib = (
                float(available_override_gib)
                if available_override_gib is not None
                else self.read_host_memory().available_gib
            )
            req_gib = float(estimated_rss_mib) / 1024.0
            required_preload_gib = self.compute_required_preload_gib(
                estimated_rss_mib=estimated_rss_mib,
                min_reserve_gib=self.min_available_ram_gib,
                safety_margin_gib=margin,
            )
            projected_gib = round(avail_gib - req_gib, 3)

            if _SHARED_STATE.loading_in_progress is not None:
                msg = (
                    f"DENIED load for {model_id}: simultaneous load blocked "
                    f"({_SHARED_STATE.loading_in_progress} is currently loading)."
                )
                logger.warning(msg)
                return ResourceDecision(
                    allowed=False,
                    reason=msg,
                    available_before_gib=avail_gib,
                    projected_after_gib=projected_gib,
                    min_reserve_gib=self.min_available_ram_gib,
                    required_preload_gib=required_preload_gib,
                )

            to_unload: list[str] = []
            if exclusive_heavy and _SHARED_STATE.active_models:
                to_unload.extend(_SHARED_STATE.active_models.keys())
            elif is_primary_llm and _SHARED_STATE.active_primary_llm and _SHARED_STATE.active_primary_llm != model_id:
                to_unload.append(_SHARED_STATE.active_primary_llm)

            if avail_gib < required_preload_gib or projected_gib < self.min_available_ram_gib:
                msg = (
                    f"DENIED load for {model_id}: available={avail_gib:.2f} GiB < required_preload={required_preload_gib:.2f} GiB "
                    f"(projected_after={projected_gib:.2f} GiB, floor={self.min_available_ram_gib:.2f} GiB, est_rss={req_gib:.2f} GiB)."
                )
                logger.warning(msg)
                return ResourceDecision(
                    allowed=False,
                    reason=msg,
                    available_before_gib=avail_gib,
                    projected_after_gib=projected_gib,
                    min_reserve_gib=self.min_available_ram_gib,
                    required_preload_gib=required_preload_gib,
                    requires_unload_of=tuple(to_unload),
                )

            return ResourceDecision(
                allowed=True,
                reason="OK: within >= 3.00 GiB host RAM reserve + safety margin",
                available_before_gib=avail_gib,
                projected_after_gib=projected_gib,
                min_reserve_gib=self.min_available_ram_gib,
                required_preload_gib=required_preload_gib,
                requires_unload_of=tuple(to_unload),
            )

    def begin_load(
        self,
        model_id: str,
        estimated_rss_mib: float,
        is_primary_llm: bool = False,
        exclusive_heavy: bool = False,
        safety_margin_gib: Optional[float] = None,
        available_override_gib: Optional[float] = None,
    ) -> ResourceDecision:
        """Atomically checks gate & acquires the process-wide single-load lock."""
        with _SHARED_STATE.lock:
            dec = self.can_load(
                model_id=model_id,
                estimated_rss_mib=estimated_rss_mib,
                is_primary_llm=is_primary_llm,
                exclusive_heavy=exclusive_heavy,
                safety_margin_gib=safety_margin_gib,
                available_override_gib=available_override_gib,
            )
            if not dec.allowed:
                raise RuntimeError(dec.reason)
            if dec.requires_unload_of:
                raise RuntimeError(
                    f"Must unload active models {dec.requires_unload_of} before loading {model_id}"
                )
            _SHARED_STATE.loading_in_progress = model_id
            return dec

    def commit_load(self, model_id: str, measured_rss_mib: float, is_primary_llm: bool = False) -> None:
        with _SHARED_STATE.lock:
            if _SHARED_STATE.loading_in_progress == model_id:
                _SHARED_STATE.loading_in_progress = None
            _SHARED_STATE.active_models[model_id] = float(measured_rss_mib)
            if is_primary_llm:
                _SHARED_STATE.active_primary_llm = model_id

    def abort_load(self, model_id: str) -> None:
        with _SHARED_STATE.lock:
            if _SHARED_STATE.loading_in_progress == model_id:
                _SHARED_STATE.loading_in_progress = None

    def register_loaded(self, model_id: str, measured_rss_mib: float, is_primary_llm: bool = False) -> None:
        self.commit_load(model_id, measured_rss_mib, is_primary_llm=is_primary_llm)

    def register_unloaded(self, model_id: str) -> None:
        with _SHARED_STATE.lock:
            _SHARED_STATE.active_models.pop(model_id, None)
            if _SHARED_STATE.active_primary_llm == model_id:
                _SHARED_STATE.active_primary_llm = None

    def check_post_load_health(
        self,
        model_id: str,
        pid: Optional[int] = None,
        available_override_gib: Optional[float] = None,
    ) -> PostLoadHealth:
        """Detects unexpected post-load RAM breaches (does not prevent them after the fact)."""
        avail_gib = (
            float(available_override_gib)
            if available_override_gib is not None
            else self.read_host_memory().available_gib
        )
        rss_mib = 0.0
        if pid is not None:
            rss_mib = round(psutil.Process(pid).memory_info().rss / BYTES_PER_MIB, 1)
        else:
            with _SHARED_STATE.lock:
                rss_mib = _SHARED_STATE.active_models.get(model_id, 0.0)

        if avail_gib < self.min_available_ram_gib:
            msg = (
                f"BREACH after loading {model_id}: host available RAM {avail_gib:.2f} GiB "
                f"< {self.min_available_ram_gib:.2f} GiB floor; unload required."
            )
            logger.error(msg)
            return PostLoadHealth(
                healthy=False,
                available_after_gib=avail_gib,
                measured_rss_mib=rss_mib,
                min_reserve_gib=self.min_available_ram_gib,
                reason=msg,
            )
        return PostLoadHealth(
            healthy=True,
            available_after_gib=avail_gib,
            measured_rss_mib=rss_mib,
            min_reserve_gib=self.min_available_ram_gib,
            reason="OK: host RAM remains above >= 3.00 GiB floor",
        )
