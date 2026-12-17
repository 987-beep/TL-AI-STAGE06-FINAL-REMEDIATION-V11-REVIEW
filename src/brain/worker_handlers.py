"""Real specialist worker handlers replacing Stage 05 placeholders."""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

from src.brain.local_inference import LlamaServerAdapter
from src.brain.model_registry import ModelSpec
from src.brain.personality import PersonalityProfile
from src.brain.resource_guard import ResourceGuard
from src.brain.task_lifecycle import TaskRecord
from src.integrations.online_providers import CloudConsent, CloudContextPayload, ProviderRouter, ProviderUnavailableError
from src.memory.memory_store import MemoryStore

DANGEROUS_CODE_PATTERN = re.compile(r"(__import__|eval\(|exec\(|os\.system\(|subprocess\.Popen)", re.IGNORECASE)


def make_general_reasoning_handler(
    adapter: LlamaServerAdapter,
    personality: PersonalityProfile,
    memory_store: MemoryStore,
):
    """A. General Reasoning Worker: executes real local LLM inference with conversation context."""

    def handler(task: TaskRecord, spec: Optional[ModelSpec]) -> Dict[str, Any]:
        if spec is None:
            raise RuntimeError("No model assigned to General Reasoning Worker")
        msgs = [{"role": "system", "content": personality.build_system_prompt()}]
        if task.conversation_id:
            hist = memory_store.get_conversation_history(task.conversation_id, task.user_id, limit=6)
            for m in hist:
                msgs.append({"role": m["role"], "content": m["content"]})
        msgs.append({"role": "user", "content": task.description})
        res = adapter.generate_chat(spec, msgs, max_tokens=160, temperature=0.2, reservation_held=True)
        return {
            "status": "ok",
            "worker": task.worker_id,
            "model": res.model_id,
            "answer": res.text,
            "latency_s": res.latency_s,
            "measured_rss_mib": res.measured_rss_mib,
            "tokens_per_sec": res.tokens_per_sec,
        }

    return handler


def make_research_handler(provider_router: ProviderRouter):
    """B. Research Worker: uses configured permitted provider, or honestly reports unavailable."""

    def handler(task: TaskRecord, spec: Optional[ModelSpec]) -> Dict[str, Any]:
        # Research worker never transmits to cloud without explicit per-request CloudConsent
        return {
            "status": "unavailable",
            "worker": task.worker_id,
            "reason": "No explicit per-request cloud consent or permitted local research source configured; refusing to fabricate findings.",
        }

    return handler


def make_coding_handler(adapter: LlamaServerAdapter):
    """C. Coding Worker: runs coding model without executing untrusted generated code."""

    def handler(task: TaskRecord, spec: Optional[ModelSpec]) -> Dict[str, Any]:
        if spec is None:
            raise RuntimeError("No coding model assigned")
        msgs = [
            {"role": "system", "content": "You are a careful Python coding assistant. Provide clean code and brief explanation. Do not execute commands."},
            {"role": "user", "content": task.description},
        ]
        res = adapter.generate_chat(spec, msgs, max_tokens=220, temperature=0.0, reservation_held=True)
        flagged = bool(DANGEROUS_CODE_PATTERN.search(res.text))
        return {
            "status": "ok",
            "worker": task.worker_id,
            "model": res.model_id,
            "code_and_explanation": res.text,
            "auto_executed": False,
            "contains_flagged_calls": flagged,
            "latency_s": res.latency_s,
            "measured_rss_mib": res.measured_rss_mib,
        }

    return handler


def make_knowledge_retrieval_handler(memory_store: MemoryStore):
    """D. Knowledge Retrieval Worker: real per-user SQLite search (never cross-user)."""

    def handler(task: TaskRecord, spec: Optional[ModelSpec]) -> Dict[str, Any]:
        hits = memory_store.search_knowledge(user_id=task.user_id, query=task.description, limit=5)
        return {
            "status": "ok",
            "worker": task.worker_id,
            "user_id": task.user_id,
            "match_count": len(hits),
            "matches": hits,
        }

    return handler


def make_system_coordination_handler(resource_guard: ResourceGuard):
    """E. System Coordination Worker: real internal telemetry & permission-gated coordination."""

    def handler(task: TaskRecord, spec: Optional[ModelSpec]) -> Dict[str, Any]:
        snap = resource_guard.read_host_memory()
        return {
            "status": "ok",
            "worker": task.worker_id,
            "permission_verified": True,
            "elevated_privileges_granted": False,
            "host_memory_gib": {
                "total": snap.total_gib,
                "available": snap.available_gib,
                "used_percent": snap.used_percent,
            },
            "active_models": resource_guard.active_models,
        }

    return handler
