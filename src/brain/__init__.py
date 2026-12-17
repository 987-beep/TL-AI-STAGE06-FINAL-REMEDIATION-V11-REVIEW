"""Core brain foundation: resource guard and model registry."""

from .resource_guard import HostMemorySnapshot, ResourceDecision, ResourceGuard
from .model_registry import CapabilityRole, ModelSpec, ModelRegistry

__all__ = [
    "CapabilityRole",
    "HostMemorySnapshot",
    "ModelRegistry",
    "ModelSpec",
    "ResourceDecision",
    "ResourceGuard",
]
