"""Specialist worker registration, bounded queue, lifecycle & ResourceGuard coordination."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set

from src.brain.model_registry import ModelRegistry, ModelSpec
from src.brain.resource_guard import ResourceGuard
from src.brain.task_lifecycle import TERMINAL_STATES, TaskRecord, TaskStatus
from src.memory.memory_store import MemoryStore

logger = logging.getLogger("tl_ai.worker_orchestrator")


@dataclass
class WorkerSpec:
    worker_id: str
    category: str
    supported_tasks: Set[str]
    assigned_model_id: str
    enabled: bool = True
    requires_permission: bool = False
    max_retries: int = 1
    handler: Optional[Callable[[TaskRecord, Optional[ModelSpec]], Dict[str, object]]] = None


class WorkerOrchestrator:
    """Manages specialist workers, bounded queues, retries, cancellation & ResourceGuard."""

    def __init__(
        self,
        registry: ModelRegistry,
        resource_guard: ResourceGuard,
        memory_store: Optional[MemoryStore] = None,
        max_queue_size: int = 16,
    ) -> None:
        self.registry = registry
        self.resource_guard = resource_guard
        self.memory_store = memory_store
        self.max_queue_size = max_queue_size
        self._workers: Dict[str, WorkerSpec] = {}
        self._tasks: Dict[str, TaskRecord] = {}
        self._active_idempotency: Set[str] = set()
        self._queued_ids: List[str] = []

    def register_worker(self, spec: WorkerSpec) -> None:
        self._workers[spec.worker_id] = spec

    def set_worker_enabled(self, worker_id: str, enabled: bool) -> WorkerSpec:
        if worker_id not in self._workers:
            raise KeyError(f"Unknown worker_id: {worker_id}")
        self._workers[worker_id].enabled = enabled
        return self._workers[worker_id]

    def list_workers(self) -> List[Dict[str, object]]:
        return [
            {
                "worker_id": w.worker_id,
                "category": w.category,
                "supported_tasks": sorted(w.supported_tasks),
                "assigned_model_id": w.assigned_model_id,
                "enabled": w.enabled,
                "requires_permission": w.requires_permission,
                "max_retries": w.max_retries,
            }
            for w in self._workers.values()
        ]

    def find_worker_for_task(self, task_type: str) -> Optional[WorkerSpec]:
        for w in self._workers.values():
            if w.enabled and task_type in w.supported_tasks:
                return w
        return None

    def _persist_task(self, task: TaskRecord) -> None:
        if self.memory_store is None:
            return
        import json
        self.memory_store.save_task(
            task_id=task.task_id,
            user_id=task.user_id,
            conversation_id=task.conversation_id,
            description=task.description,
            status=task.status.value,
            worker_id=task.worker_id,
            model_id=task.model_id,
            result_json=json.dumps(task.result) if task.result is not None else "",
            error_text=task.error,
            completed_ts=task.completed_ts,
        )
        if task.transitions:
            last = task.transitions[-1]
            self.memory_store.record_task_transition(
                task.task_id, last.from_status.value, last.to_status.value, last.note
            )

    def submit_task(
        self,
        user_id: str,
        description: str,
        task_type: str,
        conversation_id: str = "",
        idempotency_key: Optional[str] = None,
        permission_granted: bool = False,
        execute_immediately: bool = True,
    ) -> TaskRecord:
        if idempotency_key and idempotency_key in self._active_idempotency:
            raise ValueError(f"Duplicate active task blocked for idempotency_key={idempotency_key}")
        if len(self._queued_ids) >= self.max_queue_size:
            raise RuntimeError("Task queue full (backpressure active)")

        task = TaskRecord(
            task_id=str(uuid.uuid4()),
            user_id=user_id,
            conversation_id=conversation_id,
            description=description,
            task_type=task_type,
            idempotency_key=idempotency_key,
        )
        if idempotency_key:
            self._active_idempotency.add(idempotency_key)
        self._tasks[task.task_id] = task
        self._persist_task(task)

        worker = self.find_worker_for_task(task_type)
        if worker is None:
            task.transition(TaskStatus.FAILED, f"No enabled worker for task_type={task_type}")
            task.error = f"No enabled worker for {task_type}"
            self._release_idempotency(task)
            self._persist_task(task)
            return task

        task.worker_id = worker.worker_id
        task.model_id = worker.assigned_model_id
        task.max_retries = worker.max_retries
        task.transition(TaskStatus.CLASSIFIED, f"Matched worker={worker.worker_id}")
        self._persist_task(task)

        if worker.requires_permission and not permission_granted:
            task.transition(TaskStatus.WAITING_FOR_PERMISSION, "Explicit user permission required")
            self._persist_task(task)
            return task

        task.transition(TaskStatus.PLANNED, f"Assigned model={worker.assigned_model_id}")
        task.transition(TaskStatus.QUEUED, "Added to bounded queue")
        self._queued_ids.append(task.task_id)
        self._persist_task(task)

        if execute_immediately:
            return self.execute_task(task.task_id)
        return task

    def execute_task(self, task_id: str, available_override_gib: Optional[float] = None) -> TaskRecord:
        task = self._tasks[task_id]
        if task.status in TERMINAL_STATES or task.status == TaskStatus.WAITING_FOR_PERMISSION:
            return task
        if task_id in self._queued_ids:
            self._queued_ids.remove(task_id)

        worker = self._workers[task.worker_id]
        spec = self.registry.get(task.model_id) if task.model_id else None

        while True:
            if task.status == TaskStatus.CANCELLED:
                self._release_idempotency(task)
                self._persist_task(task)
                return task

            reserved = False
            try:
                if spec is not None:
                    is_primary = spec.role.value in ("primary_router_llm", "gated_reasoning_llm")
                    exclusive = spec.role.value == "vision_language"
                    dec = self.resource_guard.can_load(
                        spec.model_id,
                        spec.estimated_rss_mib,
                        is_primary_llm=is_primary,
                        exclusive_heavy=exclusive,
                        safety_margin_gib=spec.safety_margin_gib,
                        available_override_gib=available_override_gib,
                    )
                    if not dec.allowed or dec.requires_unload_of:
                        task.transition(TaskStatus.WAITING_FOR_RESOURCE, dec.reason)
                        self._persist_task(task)
                        return task
                    self.resource_guard.begin_load(
                        spec.model_id,
                        spec.estimated_rss_mib,
                        is_primary_llm=is_primary,
                        exclusive_heavy=exclusive,
                        safety_margin_gib=spec.safety_margin_gib,
                        available_override_gib=available_override_gib,
                    )
                    reserved = True

                task.attempts += 1
                task.transition(TaskStatus.RUNNING, f"Attempt {task.attempts}")
                self._persist_task(task)

                if worker.handler is not None:
                    out = worker.handler(task, spec)
                else:
                    out = {"status": "contract_ready", "worker": worker.worker_id, "model": task.model_id}

                if spec is not None and reserved:
                    self.resource_guard.commit_load(
                        spec.model_id, spec.estimated_rss_mib, is_primary_llm=(spec.role.value in ("primary_router_llm", "gated_reasoning_llm"))
                    )
                    reserved = False

                task.transition(TaskStatus.VALIDATING, "Validating worker output")
                if not isinstance(out, dict):
                    raise ValueError("Worker returned non-dict untrusted output")
                task.result = out
                task.transition(TaskStatus.COMPLETED, "Completed successfully")
                if spec is not None:
                    self.resource_guard.register_unloaded(spec.model_id)
                self._release_idempotency(task)
                self._persist_task(task)
                return task
            except Exception as exc:
                if spec is not None and reserved:
                    self.resource_guard.abort_load(spec.model_id)
                if spec is not None:
                    self.resource_guard.register_unloaded(spec.model_id)
                task.error = f"{type(exc).__name__}: {exc}"
                if task.attempts <= task.max_retries:
                    task.transition(TaskStatus.RETRYING, task.error)
                    self._persist_task(task)
                    continue
                task.transition(TaskStatus.FAILED, task.error)
                self._release_idempotency(task)
                self._persist_task(task)
                return task

    def cancel_task(self, task_id: str, user_id: Optional[str] = None) -> TaskRecord:
        if task_id not in self._tasks:
            raise KeyError(f"Unknown task_id: {task_id}")
        task = self._tasks[task_id]
        if user_id is not None and task.user_id != user_id:
            raise PermissionError("Cross-user task cancellation denied")
        if task.status not in TERMINAL_STATES:
            task.transition(TaskStatus.CANCELLED, "Cancelled by user/system")
            if task_id in self._queued_ids:
                self._queued_ids.remove(task_id)
            if task.model_id:
                self.resource_guard.abort_load(task.model_id)
                self.resource_guard.register_unloaded(task.model_id)
            self._release_idempotency(task)
            self._persist_task(task)
        return task

    def get_task(self, task_id: str) -> TaskRecord:
        if task_id not in self._tasks:
            raise KeyError(f"Unknown task_id: {task_id}")
        return self._tasks[task_id]

    def _release_idempotency(self, task: TaskRecord) -> None:
        if task.idempotency_key:
            self._active_idempotency.discard(task.idempotency_key)
