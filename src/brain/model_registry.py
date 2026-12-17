"""Typed Model Registry for Stage 04 selected models and excluded assets."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional


class CapabilityRole(str, Enum):
    PRIMARY_ROUTER_LLM = "primary_router_llm"
    GATED_REASONING_LLM = "gated_reasoning_llm"
    CODING_SPECIALIST = "coding_specialist"
    VISION_LANGUAGE = "vision_language"
    EMBEDDING = "embedding"
    SPEECH_TO_TEXT_EN = "speech_to_text_en"
    SPEECH_TO_TEXT_HI = "speech_to_text_hi"
    TEXT_TO_SPEECH_EN = "text_to_speech_en"
    VAD = "vad"
    VISION_DETECTOR = "vision_detector"
    VISION_RECOGNIZER = "vision_recognizer"
    VISION_LANDMARKER = "vision_landmarker"
    EXCLUDED = "excluded"


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    filename: str
    path: str
    role: CapabilityRole
    selection_tier: str  # primary | fallback | on_demand | experimental | excluded
    status: str          # VERIFIED | VERIFIED_GATED | VERIFIED_WITH_LIMITS | EXPERIMENTAL | BLOCKED | EXCLUDED
    estimated_rss_mib: float
    safety_margin_gib: float = 0.25
    sha256: Optional[str] = None
    companion_path: Optional[str] = None
    notes: str = ""

    def validate_files_exist(self) -> bool:
        if not os.path.exists(self.path):
            return False
        if self.companion_path and not os.path.exists(self.companion_path):
            return False
        return True

    def verify_sha256(self) -> bool:
        if not self.sha256 or not os.path.isfile(self.path):
            return False
        h = hashlib.sha256()
        with open(self.path, "rb") as f:
            while True:
                chunk = f.read(8 * 1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest().lower() == self.sha256.lower()


class ModelRegistry:
    """Loads and validates selected_models.json without modifying underlying binaries."""

    def __init__(self, models: Dict[str, ModelSpec]) -> None:
        self._models = models

    @classmethod
    def from_json(cls, json_path: str | Path) -> "ModelRegistry":
        with open(json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict) or "models" not in raw or not isinstance(raw["models"], list):
            raise ValueError("Invalid registry JSON: missing 'models' list")
        models: Dict[str, ModelSpec] = {}
        for item in raw["models"]:
            for req in ("model_id", "filename", "path", "role", "selection_tier", "status", "estimated_rss_mib"):
                if req not in item:
                    raise ValueError(f"Invalid registry entry: missing required field '{req}'")
            mid = item["model_id"]
            if mid in models:
                raise ValueError(f"Duplicate model_id in registry: {mid}")
            spec = ModelSpec(
                model_id=mid,
                filename=item["filename"],
                path=item["path"],
                role=CapabilityRole(item["role"]),
                selection_tier=item["selection_tier"],
                status=item["status"],
                estimated_rss_mib=float(item["estimated_rss_mib"]),
                safety_margin_gib=float(item.get("safety_margin_gib", 0.25)),
                sha256=item.get("sha256"),
                companion_path=item.get("companion_path"),
                notes=item.get("notes", ""),
            )
            models[mid] = spec
        return cls(models)

    def get(self, model_id: str) -> ModelSpec:
        if model_id not in self._models:
            raise KeyError(f"Unknown model_id: {model_id}")
        return self._models[model_id]

    def by_role(self, role: CapabilityRole, include_excluded: bool = False) -> List[ModelSpec]:
        out = [m for m in self._models.values() if m.role == role]
        if not include_excluded:
            out = [m for m in out if m.selection_tier != "excluded"]
        return out

    def active_candidates(self) -> List[ModelSpec]:
        return [m for m in self._models.values() if m.selection_tier != "excluded"]

    def excluded_models(self) -> List[ModelSpec]:
        return [m for m in self._models.values() if m.selection_tier == "excluded"]
