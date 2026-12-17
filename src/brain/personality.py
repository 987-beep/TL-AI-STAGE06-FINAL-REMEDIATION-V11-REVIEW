"""Configurable, versioned personality profile separated from model weights."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class PersonalityProfile:
    schema_version: str = "1.0.0"
    name: str = "TL AI"
    persona: str = "friendly_male"
    tone: List[str] = field(default_factory=lambda: ["intelligent", "humorous", "natural", "helpful"])
    supported_languages: List[str] = field(default_factory=lambda: ["en", "hi", "hinglish"])
    default_language: str = "en"
    concise_by_default: bool = True
    single_unified_voice: bool = True

    @classmethod
    def from_json(cls, path: str | Path) -> "PersonalityProfile":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        ident = data.get("identity", {})
        lang = data.get("language_preferences", {})
        style = data.get("communication_style", {})
        beh = data.get("response_behavior", {})
        return cls(
            schema_version=data.get("schema_version", "1.0.0"),
            name=ident.get("name", "TL AI"),
            persona=ident.get("persona", "friendly_male"),
            tone=list(data.get("tone", ["intelligent", "humorous", "natural", "helpful"])),
            supported_languages=list(lang.get("supported", ["en", "hi", "hinglish"])),
            default_language=lang.get("default", "en"),
            concise_by_default=bool(style.get("concise_by_default", True)),
            single_unified_voice=bool(beh.get("single_unified_voice", True)),
        )

    def update(self, **kwargs: Any) -> "PersonalityProfile":
        for k, v in kwargs.items():
            if not hasattr(self, k):
                raise ValueError(f"Unknown personality field: {k}")
            if k == "default_language" and v not in self.supported_languages:
                raise ValueError(f"Unsupported default_language: {v}")
            setattr(self, k, v)
        return self

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "persona": self.persona,
            "tone": list(self.tone),
            "supported_languages": list(self.supported_languages),
            "default_language": self.default_language,
            "concise_by_default": self.concise_by_default,
            "single_unified_voice": self.single_unified_voice,
        }

    def build_system_prompt(self, user_language: str | None = None) -> str:
        lang = user_language if user_language in self.supported_languages else self.default_language
        tone_str = ", ".join(self.tone)
        return (
            f"You are {self.name} ({self.persona} persona). "
            f"Tone: {tone_str}. Language: {lang}. "
            "Maintain one consistent voice, be honest about uncertainties or limits, "
            "and never fabricate memories or tool results."
        )
