"""Consistent task lifecycle state machine and transition tracking."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set


class TaskStatus(str, Enum):
    CREATED = "CREATED"
    CLASSIFIED = "CLASSIFIED"
    PLANNED = "PLANNED"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    VALIDATING = "VALIDATING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    WAITING_FOR_PERMISSION = "WAITING_FOR_PERMISSION"
    WAITING_FOR_RESOURCE = "WAITING_FOR_RESOURCE"
    RETRYING = "RETRYING"


TERMINAL_STATES: Set[TaskStatus] = {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}


@dataclass
class TaskTransition:
    from_status: TaskStatus
    to_status: TaskStatus
    note: str
    ts: float = field(default_factory=time.time)


@dataclass
class TaskRecord:
    task_id: str
    user_id: str
    conversation_id: str
    description: str
    task_type: str
    status: TaskStatus = TaskStatus.CREATED
    worker_id: str = ""
    model_id: str = ""
    attempts: int = 0
    max_retries: int = 1
    result: Optional[Dict[str, object]] = None
    error: str = ""
    idempotency_key: Optional[str] = None
    created_ts: float = field(default_factory=time.time)
    completed_ts: Optional[float] = None
    transitions: List[TaskTransition] = field(default_factory=list)

    def transition(self, new_status: TaskStatus, note: str = "") -> None:
        if self.status in TERMINAL_STATES:
            raise RuntimeError(f"Cannot transition terminal task {self.task_id} ({self.status} -> {new_status})")
        prev = self.status
        self.status = new_status
        self.transitions.append(TaskTransition(prev, new_status, note))
        if new_status in TERMINAL_STATES:
            self.completed_ts = time.time()
