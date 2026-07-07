"""Pluggable LLM metadata extraction.

Provides an interface for extracting correctness metadata from memory text
using an LLM.  The default implementation uses the OpenAI API.

Key design decisions:
- LLM is NEVER called in the hot path by default
- Used only for: metadata hydration on write, lazy extraction, backfill
- Source weight caps extractor confidence
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any


_EXTRACTION_PROMPT = """\
Extract correctness metadata from this memory.

Memory:
{text}

User ID: {user_id}

Return JSON only:

{{
  "subject": "...",
  "predicate": "...",
  "object": "...",
  "scope": {{
    "user_id": "{user_id}",
    "project_id": null,
    "domain": null
  }},
  "kind": "preference|fact|rule|correction|temporary|critical",
  "confidence": 0.0,
  "importance": 0.0,
  "source": "explicit_user_correction|explicit_user_statement|observed|inferred|unknown",
  "valid_until": null
}}
"""


def source_weight(source: str) -> float:
    """Deterministic source weight."""
    from memory_correctness.normalizer import _source_weight
    return _source_weight(source)


class LLMExtractor(ABC):
    """Abstract interface for LLM-based metadata extraction."""

    @abstractmethod
    def extract(self, text: str, user_id: str) -> dict[str, Any]:
        """Extract correctness metadata from memory text."""


class NoOpExtractor(LLMExtractor):
    """Extractor that returns empty metadata (no LLM dependency)."""

    def extract(self, text: str, user_id: str) -> dict[str, Any]:
        return {
            "subject": None,
            "predicate": None,
            "object": None,
            "scope": {"user_id": user_id},
            "kind": "fact",
            "confidence": 0.5,
            "importance": 0.5,
            "source": "unknown",
            "source_weight": 0.3,
        }


class OpenAIExtractor(LLMExtractor):
    """Extract metadata using the OpenAI API."""

    def __init__(self, client: Any, model: str = "gpt-5.4-mini") -> None:
        self.client = client
        self.model = model

    def extract(self, text: str, user_id: str) -> dict[str, Any]:
        prompt = _EXTRACTION_PROMPT.format(text=text, user_id=user_id)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content

        try:
            meta = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return NoOpExtractor().extract(text, user_id)

        src = meta.get("source", "unknown")
        sw = source_weight(src)
        meta["source_weight"] = sw
        meta["confidence"] = min(float(meta.get("confidence", 0.5)), sw)

        return meta


def extract_correctness_metadata(
    text: str,
    user_id: str,
    extractor: LLMExtractor | None = None,
) -> dict[str, Any]:
    """High-level extraction function."""
    ext = extractor or NoOpExtractor()
    return ext.extract(text, user_id)
