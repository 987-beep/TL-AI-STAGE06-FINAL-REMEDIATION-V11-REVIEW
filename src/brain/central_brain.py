"""Central AI Brain coordinating context, intent, planning, real inference, policy & recovery."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.brain.local_inference import LlamaServerAdapter, LocalInferenceError
from src.brain.model_registry import ModelRegistry
from src.brain.personality import PersonalityProfile
from src.brain.resource_guard import ResourceGuard
from src.brain.worker_handlers import (
    make_coding_handler,
    make_general_reasoning_handler,
    make_knowledge_retrieval_handler,
    make_research_handler,
    make_system_coordination_handler,
)
from src.brain.worker_orchestrator import WorkerOrchestrator, WorkerSpec
from src.integrations.free_router_policy import FreeRouterPolicy
from src.integrations.online_providers import CloudConsent, CloudContextPayload, ProviderRouter, ProviderUnavailableError
from src.memory.memory_store import MemoryStore

logger = logging.getLogger("tl_ai.central_brain")


@dataclass(frozen=True)
class IntentClassification:
    task_type: str
    requires_main_reasoning: bool
    requires_permission: bool
    reason: str


@dataclass(frozen=True)
class ModelSelectionResult:
    execution_target: str  # free_online | local | denied
    model_id: str
    reason: str


class InstructionIntentAnalyzer:
    """Deterministic pre-router intent classifier (keeps 0.6B strictly for light routing)."""

    FORBIDDEN_PREFIXES = ("run shell", "rm -rf", "format drive", "send whatsapp", "move mouse", "click ")

    def analyze(self, message: str) -> IntentClassification:
        low = (message or "").strip().lower()
        if not low:
            raise ValueError("Message cannot be empty")
        for bad in self.FORBIDDEN_PREFIXES:
            if bad in low:
                return IntentClassification("system_coordination", False, True, f"Sensitive/out-of-scope action: {bad}")
        if any(k in low for k in ("python", "bug", "function", "code", "algorithm", "refactor")):
            return IntentClassification("coding", True, False, "Coding assistance requested")
        if any(k in low for k in ("search knowledge", "find doc", "retrieve", "notes about")):
            return IntentClassification("knowledge_retrieval", False, False, "Knowledge retrieval requested")
        if any(k in low for k in ("image", "screenshot", "picture", "what is in this photo")):
            return IntentClassification("vision_language", True, False, "Vision-language analysis requested")
        if any(k in low for k in ("research", "summarize", "compare", "analyze")):
            return IntentClassification("research_info", True, False, "Research/information processing requested")
        if len(low.split()) <= 5 and any(g in low for g in ("hi", "hello", "hey", "status", "ping")):
            return IntentClassification("simple_route", False, False, "Lightweight greeting/routing")
        return IntentClassification("general_conversation", True, False, "General conversational reasoning")


class PermissionPolicyManager:
    """Blocks untrusted or out-of-scope autonomous operations in Stage 05."""

    BLOCKED_ACTIONS = ("shell_exec", "autonomous_pc_control", "whatsapp_send", "biometric_in_chat")

    def check_message_allowed(self, message: str) -> None:
        low = message.lower()
        if "biometric_template" in low or "sface_vector" in low:
            raise PermissionError("Biometric templates are restricted to the separate BiometricVault")

    def check_tool_call_allowed(self, tool_name: str, args: Dict[str, Any]) -> bool:
        if tool_name in self.BLOCKED_ACTIONS:
            logger.warning("Blocked unauthorized tool call: %s", tool_name)
            return False
        if not isinstance(args, dict):
            return False
        return True


class ResultValidator:
    """Treats all model/worker output as untrusted input."""

    DANGEROUS_PATTERN = re.compile(r"(__import__|eval\(|exec\(|os\.system\(|subprocess\.Popen)", re.IGNORECASE)

    def validate_text_response(self, text: str) -> str:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Empty or invalid model response")
        return text.strip()

    def validate_tool_payload(self, payload: Dict[str, Any], policy_mgr: PermissionPolicyManager) -> Dict[str, Any]:
        tool_name = str(payload.get("tool", ""))
        args = payload.get("arguments", {})
        if not policy_mgr.check_tool_call_allowed(tool_name, args):
            raise PermissionError(f"Tool call '{tool_name}' rejected by PermissionPolicyManager")
        return payload


class ModelSelectionEngine:
    """Selects one best model per task, enforcing Stage 04 roles, ResourceGuard & Free-First routing."""

    ROLE_MODEL_MAP = {
        "simple_route": "qwen3_0_6b_tools",
        "general_conversation": "qwen2_5_1_5b_instruct",
        "research_info": "qwen2_5_1_5b_instruct",
        "coding": "qwen2_5_coder_1_5b",
        "knowledge_retrieval": "qwen3_embedding_0_6b",
        "vision_language": "qwen2_5_vl_3b",
        "system_coordination": "qwen3_0_6b_tools",
    }

    def __init__(
        self,
        registry: ModelRegistry,
        resource_guard: ResourceGuard,
        free_router_policy: FreeRouterPolicy,
        provider_router: ProviderRouter,
    ) -> None:
        self.registry = registry
        self.resource_guard = resource_guard
        self.free_router_policy = free_router_policy
        self.provider_router = provider_router

    def select_for_task(
        self,
        task_type: str,
        cloud_consent_approved: bool = False,
        available_override_gib: Optional[float] = None,
    ) -> ModelSelectionResult:
        model_id = self.ROLE_MODEL_MAP.get(task_type, "qwen2_5_1_5b_instruct")
        spec = self.registry.get(model_id)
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
        local_ok = dec.allowed and spec.validate_files_exist()
        # Local processing is the strict default; cloud requires explicit per-request consent
        if cloud_consent_approved and self.provider_router.any_free_available():
            return ModelSelectionResult("free_online", "free_online_tier", "Explicit per-request cloud consent approved")
        if local_ok:
            return ModelSelectionResult("local", spec.model_id, f"Selected {spec.filename}: {dec.reason}")
        return ModelSelectionResult("denied", spec.model_id, f"Local RAM gate denied ({dec.reason}); cloud consent not approved or unavailable")


class CentralBrain:
    """Unified Central AI Brain owning context, personality, real inference, routing & recovery."""

    def __init__(
        self,
        registry: ModelRegistry,
        resource_guard: ResourceGuard,
        memory_store: MemoryStore,
        personality: Optional[PersonalityProfile] = None,
        free_router_policy: Optional[FreeRouterPolicy] = None,
        provider_router: Optional[ProviderRouter] = None,
        local_adapter: Optional[LlamaServerAdapter] = None,
    ) -> None:
        self.registry = registry
        self.resource_guard = resource_guard
        self.memory_store = memory_store
        self.personality = personality or PersonalityProfile()
        self.free_router_policy = free_router_policy or FreeRouterPolicy()
        self.provider_router = provider_router or ProviderRouter(policy=self.free_router_policy)
        self.local_adapter = local_adapter or LlamaServerAdapter(resource_guard=self.resource_guard)

        self.intent_analyzer = InstructionIntentAnalyzer()
        self.permission_mgr = PermissionPolicyManager()
        self.result_validator = ResultValidator()
        self.model_selector = ModelSelectionEngine(
            registry=registry,
            resource_guard=resource_guard,
            free_router_policy=self.free_router_policy,
            provider_router=self.provider_router,
        )
        self.orchestrator = WorkerOrchestrator(
            registry=registry,
            resource_guard=resource_guard,
            memory_store=memory_store,
        )
        self._register_default_workers()

    def _register_default_workers(self) -> None:
        defaults = [
            WorkerSpec(
                "worker_general_reasoning",
                "general_reasoning",
                {"general_conversation", "simple_route"},
                "qwen2_5_1_5b_instruct",
                handler=make_general_reasoning_handler(self.local_adapter, self.personality, self.memory_store),
            ),
            WorkerSpec(
                "worker_research_info",
                "research_info",
                {"research_info"},
                "",
                handler=make_research_handler(self.provider_router),
            ),
            WorkerSpec(
                "worker_coding",
                "coding",
                {"coding"},
                "qwen2_5_coder_1_5b",
                handler=make_coding_handler(self.local_adapter),
            ),
            WorkerSpec(
                "worker_knowledge_retrieval",
                "knowledge_retrieval",
                {"knowledge_retrieval"},
                "",
                handler=make_knowledge_retrieval_handler(self.memory_store),
            ),
            WorkerSpec(
                "worker_system_coordination",
                "system_coordination",
                {"system_coordination"},
                "",
                requires_permission=True,
                handler=make_system_coordination_handler(self.resource_guard),
            ),
        ]
        for w in defaults:
            self.orchestrator.register_worker(w)

    def submit_message(
        self,
        user_id: str,
        conversation_id: str,
        message: str,
        language: Optional[str] = None,
        cloud_consent: Optional[CloudConsent] = None,
        available_override_gib: Optional[float] = None,
        multimodal_context: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.permission_mgr.check_message_allowed(message)
        intent = self.intent_analyzer.analyze(message)
        self.memory_store.add_message(conversation_id, user_id, "user", message)

        if intent.requires_permission:
            reply = (
                f"[{self.personality.name}] This action ({intent.reason}) requires explicit permission "
                "and autonomous PC/messaging actions are disabled in Stage 05."
            )
            self.memory_store.add_message(conversation_id, user_id, "assistant", reply, model_used="policy_gate")
            return {
                "reply": reply,
                "intent": intent.task_type,
                "execution_target": "blocked_permission",
                "model_used": "policy_gate",
                "persona": self.personality.persona,
            }

        consent_ok = bool(cloud_consent is not None and cloud_consent.approved and not cloud_consent.revoked)
        sel = self.model_selector.select_for_task(
            intent.task_type,
            cloud_consent_approved=consent_ok,
            available_override_gib=available_override_gib,
        )
        system_prompt = self.personality.build_system_prompt(language)

        if sel.execution_target == "free_online":
            self.memory_store.log_system_event(
                "cloud_consent_decision",
                "CentralBrain",
                "INFO",
                {"provider_id": cloud_consent.approved_provider_id if cloud_consent else "", "decision": "approved"},
            )
            try:
                cloud_payload = CloudContextPayload(
                    user_query=message,
                    language=language or self.personality.default_language,
                )
                resp = self.provider_router.call_free_online(cloud_payload, cloud_consent, user_id)
                clean = self.result_validator.validate_text_response(resp.text)
                self.memory_store.add_message(conversation_id, user_id, "assistant", clean, model_used=resp.provider_id)
                return {
                    "reply": clean,
                    "intent": intent.task_type,
                    "execution_target": "free_online",
                    "model_used": resp.provider_id,
                    "persona": self.personality.persona,
                }
            except (ProviderUnavailableError, PermissionError) as exc:
                self.memory_store.log_system_event(
                    "provider_fallback", "CentralBrain", "WARN", {"error_type": type(exc).__name__}
                )
                sel = self.model_selector.select_for_task(
                    intent.task_type, cloud_consent_approved=False, available_override_gib=available_override_gib
                )

        if sel.execution_target == "local":
            spec = self.registry.get(sel.model_id)
            if spec.role.value in ("vision_language", "embedding"):
                # Non-chat specialists require dedicated multimodal/vector pipelines
                msg = (
                    f"[{self.personality.name}] Task '{intent.task_type}' selected '{sel.model_id}', "
                    "which requires its dedicated multimodal/retrieval worker rather than text-only chat."
                )
                self.memory_store.add_message(conversation_id, user_id, "assistant", msg, model_used=sel.model_id)
                return {
                    "reply": msg,
                    "intent": intent.task_type,
                    "execution_target": "local_specialist_required",
                    "model_used": sel.model_id,
                    "persona": self.personality.persona,
                }

            hist = self.memory_store.get_conversation_history(conversation_id, user_id, limit=6)
            chat_msgs: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
            if multimodal_context and multimodal_context.strip():
                chat_msgs.append({"role": "system", "content": multimodal_context.strip()})
            for h in hist:
                chat_msgs.append({"role": h["role"], "content": h["content"]})

            try:
                inf = self.local_adapter.generate_chat(
                    spec, chat_msgs, max_tokens=160, temperature=0.2, available_override_gib=available_override_gib
                )
                clean = self.result_validator.validate_text_response(inf.text)
                self.memory_store.add_message(conversation_id, user_id, "assistant", clean, model_used=inf.model_id)
                self.memory_store.log_system_event(
                    "local_inference",
                    "CentralBrain",
                    "INFO",
                    {"model_id": inf.model_id, "latency_s": inf.latency_s, "rss_mib": inf.measured_rss_mib},
                )
                return {
                    "reply": clean,
                    "intent": intent.task_type,
                    "execution_target": "local",
                    "model_used": inf.model_id,
                    "latency_s": inf.latency_s,
                    "measured_rss_mib": inf.measured_rss_mib,
                    "tokens_per_sec": inf.tokens_per_sec,
                    "persona": self.personality.persona,
                }
            except (LocalInferenceError, RuntimeError, ValueError) as exc:
                self.memory_store.log_system_event(
                    "local_inference_failed", "CentralBrain", "ERROR", {"model_id": sel.model_id, "error": str(exc)}
                )
                err_reply = f"[{self.personality.name}] Local inference failed safely: {exc}"
                self.memory_store.add_message(conversation_id, user_id, "assistant", err_reply, model_used="none")
                return {
                    "reply": err_reply,
                    "intent": intent.task_type,
                    "execution_target": "failed",
                    "model_used": sel.model_id,
                    "error": str(exc),
                    "persona": self.personality.persona,
                }

        reply = (
            f"[{self.personality.name}] Cannot execute '{intent.task_type}' locally right now: {sel.reason}. "
            "No free online provider is configured/available, and paid APIs are disabled."
        )
        self.memory_store.add_message(conversation_id, user_id, "assistant", reply, model_used="none")
        self.memory_store.log_system_event("resource_denial", "CentralBrain", "WARN", {"reason": sel.reason})
        return {
            "reply": reply,
            "intent": intent.task_type,
            "execution_target": "denied",
            "model_used": "none",
            "reason": sel.reason,
            "persona": self.personality.persona,
        }

    def get_system_health(self) -> Dict[str, Any]:
        snap = self.resource_guard.read_host_memory()
        return {
            "status": "ok" if snap.available_gib >= self.resource_guard.min_available_ram_gib else "low_memory",
            "host_memory": {
                "total_gib": snap.total_gib,
                "available_gib": snap.available_gib,
                "used_percent": snap.used_percent,
                "min_reserve_gib": self.resource_guard.min_available_ram_gib,
            },
            "active_models": self.resource_guard.active_models,
            "active_primary_llm": self.resource_guard.active_primary_llm,
            "workers_count": len(self.orchestrator.list_workers()),
            "personality": self.personality.to_dict(),
        }
