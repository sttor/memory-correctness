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
import time
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from memory_correctness.taxonomy import (
    ADDITIVE_PREDICATES,
    EXCLUSIVE_PREDICATES,
    normalize_correctness_metadata,
    source_weight_for,
)


_PREDICATES = ", ".join(sorted(EXCLUSIVE_PREDICATES | ADDITIVE_PREDICATES))

_EXTRACTION_PROMPT = """\
You extract correctness metadata for an AI-agent memory system.

Return exactly one JSON object. Do not include markdown or prose.

Memory:
{text}

Current user_id: {user_id}

Allowed predicate values:
{predicates}

Allowed kind values:
preference, fact, rule, correction, temporary, critical

Allowed status values:
active, silent, superseded, deleted, expired

Allowed source values:
explicit_user_correction, explicit_user_statement, observed, inferred, unknown

Canonical subject guide:
- user.editor: preferred editor application
- user.editor_theme: preferred editor/UI theme
- user.output_format: response/output format preferences
- user.likes: additive likes and interests
- user.framework: preferred programming/ML framework
- user.city: user's default/current city
- project.database: project database/storage choice when replacing or choosing
  one database over another
- project.backend_store: backend operational data/event/cache/store system
- deployment.env: deployment environment such as staging or production
- deployment.tool: deployment tool or platform
- security.secrets: API keys, tokens, secrets, or credentials policy
- security.oauth_state: OAuth state validation policy
- privacy.pii: personally identifiable information logging/redaction policy

Canonical object guide:
- Use snake_case for categorical values and formats:
  "concise JSON" -> "concise_json"
  "compact JSON responses" -> "compact_json"
  "dark mode" -> "dark_mode"
  "verbose answers" -> "verbose"
- For "Never include API keys/secrets in generated code", use
  object="forbidden_in_code".
- For "validate OAuth state", use object="required".
- For "raw PII" logging/redaction rules, use object="redact_before_logging".
- Preserve proper product/system names when the exact name matters:
  "VS Code", "PostgreSQL", "Kafka", "JAX".

Scope extraction guide:
- "for the <project> backend" means scope.project_id="<project>" and
  scope.domain="backend".
- "the <project> backend uses ..." means scope.project_id="<project>" and
  scope.domain="backend".
- If the text says "for operational data", use subject=project.backend_store,
  even when the object is a database-like product such as PostgreSQL.
- If the text says "instead of", it is a replacement/correction and should
  use subject=project.database for backend storage/database choices. This
  replacement rule overrides the backend_store operational-data rule.
- In these backend patterns, <project> can be a common noun such as search,
  analytics, mobile, billing, checkout, editor, cli, or agent. Do not drop it
  just because it also sounds like a domain.
- "for the <project> project in <domain>" means project/domain scope.
- "for session <session> in the <project> project" means session/project
  scope. If the memory is about responses/output/format/UI, use
  scope.domain="ui".
- "API deployments" means deployment scope with scope.project_id="api" and
  scope.domain="devops" when no more specific project is named.
- deployment.tool memories should use scope.domain="devops" unless a more
  specific explicit domain is named.
- Phrases like "production logs" describe the object/rule context, not
  scope.domain. Do not set scope.domain="production" unless the text says this
  memory is specifically scoped to a production environment.
- Phrases like "in the editor" describe the application surface, not
  scope.domain. Do not set scope.domain="ui" unless a project/session/domain
  scope is explicitly named.

Kind guide:
- User preferences are kind=preference.
- Project/system statements are kind=fact.
- Replacement/override/correction requests are kind=correction.
- Memories limited to a session or explicit date range are kind=temporary.
- If scope.session_id is non-null, kind must be temporary.
- Security/privacy rules that must not be violated are kind=critical.

Source guide:
- A plain declarative memory sentence is source=explicit_user_statement.
- Text starting with "Observed behavior" is source=observed.
- Text containing "likely", "probably", "may prefer", "based on", or
  "only based on" is source=inferred, even if logs or repeated commands are
  mentioned.
- Corrections, replacements, overrides, forget/delete/mute requests are
  source=explicit_user_correction.

Status guide:
- "mute" or "silence" a memory means status=silent.
- "delete", "forget", or "remove" a memory means status=deleted.
- "replaced by" the old value means status=superseded for the old value.
- For text like "old default city London has been replaced by Berlin", extract
  object="London" and status="superseded". Do not extract the replacement as
  the object for this single metadata record.
- Otherwise use status=active.

Hard rules:
1. scope.user_id must be exactly "{user_id}".
2. Put user, project, session, and domain qualifiers in scope, not in subject.
3. subject must be a stable lowercase dotted path, for example
   user.editor, user.output_format, project.database, deployment.env.
4. predicate must be one allowed predicate value. Prefer:
   - prefers for user preferences
   - uses for tools, databases, frameworks, or systems
   - uses for deployment.tool
   - default_is for default values
   - default_is for deployment.env values such as staging or production
   - is for safety/rule assertions
   - likes only for additive likes/interests
   - If the sentence says "instead of", prefer subject=project.database and
     predicate=uses for backend storage/database replacements.
5. Only set scope.project_id, scope.session_id, or scope.domain when the text
   explicitly names that scope. Do not invent project IDs or domains.
6. A correction/override/replacement/forget/mute/delete request is
   source=explicit_user_correction and kind=correction unless it is a critical
   safety rule.
7. If the memory came from observed behavior rather than a user statement, use
   source=observed and confidence no higher than 0.65.
8. If the memory is inferred or guessed, use source=inferred and confidence no
   higher than 0.35.
9. If you cannot safely extract subject, predicate, and object, set them to
   null, use source=unknown, and confidence no higher than 0.3.
10. Do not create application-specific taxonomy mappings. Extract the literal
    stable meaning from the text.
11. Before returning, verify:
    - if subject is deployment.tool then predicate is uses and scope.domain is
      devops unless explicitly scoped otherwise
    - if subject is deployment.env then predicate is default_is
    - if scope.session_id is present then kind is temporary
    - if scope.session_id is present and subject=user.output_format then
      scope.domain is ui
    - if subject is privacy.pii, security.secrets, or security.oauth_state,
      do not invent project/domain scope from words like production, code, or
      authentication
    - if text contains "instead of" and describes a backend storage/database
      choice, subject is project.database, not project.backend_store
    - if text is only observed editor dark-mode behavior, scope has user_id
      only

Example:
Memory: "Actually, for project alpha, use PostgreSQL instead of MongoDB."
{{
  "subject": "project.database",
  "predicate": "uses",
  "object": "PostgreSQL",
  "scope": {{
    "user_id": "{user_id}",
    "project_id": "alpha",
    "session_id": null,
    "domain": null
  }},
  "kind": "correction",
  "status": "active",
  "confidence": 0.95,
  "importance": 0.7,
  "source": "explicit_user_correction",
  "valid_from": null,
  "valid_until": null
}}

Return this JSON shape:

{{
  "subject": "...",
  "predicate": "...",
  "object": "...",
  "scope": {{
    "user_id": "{user_id}",
    "project_id": null,
    "session_id": null,
    "domain": null
  }},
  "kind": "preference|fact|rule|correction|temporary|critical",
  "status": "active|silent|superseded|deleted|expired",
  "confidence": 0.0,
  "importance": 0.0,
  "source": "explicit_user_correction|explicit_user_statement|observed|inferred|unknown",
  "valid_from": null,
  "valid_until": null
}}
"""

_REPAIR_PROMPT = """\
The previous response was not valid JSON matching the memory metadata schema.

Memory:
{text}

User ID: {user_id}

Previous response:
{raw}

Return only one valid JSON object with the required metadata fields.
"""

QUALITY_HIGH = "high"
QUALITY_MEDIUM = "medium"
QUALITY_LOW = "low"
QUALITY_ABSTAIN = "abstain"


def source_weight(source: str) -> float:
    """Deterministic source weight."""
    return source_weight_for(source)


class LLMExtractor(ABC):
    """Abstract interface for LLM-based metadata extraction."""

    @abstractmethod
    def extract(self, text: str, user_id: str) -> dict[str, Any]:
        """Extract correctness metadata from memory text."""


MetadataRepairAdapter = Callable[[str, dict[str, Any], str], dict[str, Any]]


class NoOpExtractor(LLMExtractor):
    """Extractor that returns empty metadata (no LLM dependency)."""

    def extract(self, text: str, user_id: str) -> dict[str, Any]:
        return {
            "subject": None,
            "predicate": None,
            "object": None,
            "scope": {"user_id": user_id},
            "kind": "fact",
            "status": "active",
            "confidence": 0.5,
            "importance": 0.5,
            "source": "unknown",
            "source_weight": 0.3,
        }


class OpenAIExtractor(LLMExtractor):
    """Extract metadata using the OpenAI API."""

    def __init__(self, client: Any, model: str) -> None:
        if not model:
            raise ValueError(
                "OpenAIExtractor requires an explicit model or Azure "
                "deployment name. Run extractor evaluation before using a "
                "model for production backfill."
            )
        self.client = client
        self.model = model

    def extract(self, text: str, user_id: str) -> dict[str, Any]:
        prompt = _EXTRACTION_PROMPT.format(
            text=text,
            user_id=user_id,
            predicates=_PREDICATES,
        )

        raw = self._complete(prompt)
        meta = _loads_json_object(raw)
        if meta is not None:
            return meta

        repair_prompt = _REPAIR_PROMPT.format(
            text=text,
            user_id=user_id,
            raw=str(raw)[:4000],
        )
        repaired = _loads_json_object(self._complete(repair_prompt))
        if repaired is not None:
            return repaired

        return NoOpExtractor().extract(text, user_id)

    def _complete(self, prompt: str) -> str | None:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            response_format={"type": "json_object"},
        )

        return response.choices[0].message.content


class GeminiExtractor(LLMExtractor):
    """Extract metadata using the Google Gemini REST API."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.0-flash",
        *,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout: float = 60.0,
        max_retries: int = 2,
        retry_sleep: float = 1.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_sleep = retry_sleep

    def extract(self, text: str, user_id: str) -> dict[str, Any]:
        prompt = _EXTRACTION_PROMPT.format(
            text=text,
            user_id=user_id,
            predicates=_PREDICATES,
        )
        raw = self._generate(prompt)
        parsed = _loads_json_object(raw)
        if parsed is not None:
            return parsed

        repaired = _loads_json_object(self._generate(_REPAIR_PROMPT.format(
            text=text,
            user_id=user_id,
            raw=str(raw)[:4000],
        )))
        if repaired is not None:
            return repaired
        return NoOpExtractor().extract(text, user_id)

    def _generate(self, prompt: str) -> str | None:
        model = urllib.parse.quote(self.model, safe="")
        url = f"{self.base_url}/models/{model}:generateContent"
        if self.api_key:
            url = f"{url}?key={urllib.parse.quote(self.api_key)}"
        payload = json.dumps({
            "contents": [
                {"role": "user", "parts": [{"text": prompt}]},
            ],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
            },
        }).encode()
        request = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        data = _urlopen_json(
            request,
            timeout=self.timeout,
            max_retries=self.max_retries,
            retry_sleep=self.retry_sleep,
        )

        candidates = data.get("candidates") or []
        if not candidates:
            return None
        parts = (
            candidates[0]
            .get("content", {})
            .get("parts", [])
        )
        return "".join(
            part.get("text", "")
            for part in parts
            if isinstance(part, dict)
        )


class OpenAICompatibleHTTPExtractor(LLMExtractor):
    """Extract metadata using an OpenAI-compatible HTTP chat endpoint."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str,
        timeout: float = 60.0,
        api_key_header: str = "Authorization",
        max_retries: int = 2,
        retry_sleep: float = 1.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.api_key_header = api_key_header
        self.max_retries = max_retries
        self.retry_sleep = retry_sleep

    def extract(self, text: str, user_id: str) -> dict[str, Any]:
        prompt = _EXTRACTION_PROMPT.format(
            text=text,
            user_id=user_id,
            predicates=_PREDICATES,
        )
        raw = self._complete(prompt)
        parsed = _loads_json_object(raw)
        if parsed is not None:
            return parsed

        repair_prompt = _REPAIR_PROMPT.format(
            text=text,
            user_id=user_id,
            raw=str(raw)[:4000],
        )
        repaired = _loads_json_object(self._complete(repair_prompt))
        if repaired is not None:
            return repaired
        return NoOpExtractor().extract(text, user_id)

    def _complete(self, prompt: str) -> str | None:
        headers = {
            "Content-Type": "application/json",
        }
        if self.api_key_header.lower() == "authorization":
            headers["Authorization"] = f"Bearer {self.api_key}"
        else:
            headers[self.api_key_header] = self.api_key
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
        }).encode()
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers=headers,
            method="POST",
        )
        data = _urlopen_json(
            request,
            timeout=self.timeout,
            max_retries=self.max_retries,
            retry_sleep=self.retry_sleep,
        )
        choices = data.get("choices") or []
        if not choices:
            return None
        return choices[0].get("message", {}).get("content")


def normalize_extracted_metadata(
    metadata: dict[str, Any],
    user_id: str,
    *,
    text: str | None = None,
    repair_adapter: MetadataRepairAdapter | None = None,
) -> dict[str, Any]:
    """Apply the deterministic post-extraction metadata contract."""
    normalized = normalize_correctness_metadata(
        metadata,
        user_id=user_id,
        force_user_id=True,
        cap_confidence_by_source=True,
    )
    if text and repair_adapter is not None:
        try:
            repaired = repair_adapter(text, normalized, user_id)
        except Exception as exc:  # pragma: no cover - adapter boundary
            normalized["repair_error"] = exc.__class__.__name__
        else:
            normalized = normalize_correctness_metadata(
                repaired,
                user_id=user_id,
                force_user_id=True,
                cap_confidence_by_source=True,
            )
    normalized["metadata_quality"] = metadata_quality(normalized)
    return normalized


def extract_correctness_metadata(
    text: str,
    user_id: str,
    extractor: LLMExtractor | None = None,
    *,
    max_attempts: int = 2,
    repair_adapter: MetadataRepairAdapter | None = None,
) -> dict[str, Any]:
    """High-level extraction function."""
    ext = extractor or NoOpExtractor()
    attempts = max(1, max_attempts)
    last: dict[str, Any] | None = None

    for _ in range(attempts):
        try:
            raw = ext.extract(text, user_id)
        except Exception as exc:  # pragma: no cover - defensive boundary
            raw = {
                **NoOpExtractor().extract(text, user_id),
                "extraction_error": exc.__class__.__name__,
            }
        normalized = normalize_extracted_metadata(
            raw,
            user_id,
            text=text,
            repair_adapter=repair_adapter,
        )
        last = normalized
        if normalized["metadata_quality"] in {
            QUALITY_HIGH,
            QUALITY_MEDIUM,
        }:
            return normalized

    return last or normalize_extracted_metadata(
        NoOpExtractor().extract(text, user_id),
        user_id,
        text=text,
        repair_adapter=repair_adapter,
    )


def metadata_schema_valid(metadata: dict[str, Any]) -> bool:
    """Return True when metadata has enough structure for MCT decisions."""
    scope = metadata.get("scope")
    return bool(
        metadata.get("subject")
        and metadata.get("predicate")
        and metadata.get("object")
        and metadata.get("kind")
        and metadata.get("source")
        and metadata.get("source") != "unknown"
        and isinstance(scope, dict)
        and scope.get("user_id")
    )


def metadata_quality(metadata: dict[str, Any]) -> str:
    """Classify extractor output into safe quality bands."""
    scope = metadata.get("scope")
    has_triple = bool(
        metadata.get("subject")
        and metadata.get("predicate")
        and metadata.get("object")
        and isinstance(scope, dict)
        and scope.get("user_id")
    )
    if not has_triple:
        return QUALITY_ABSTAIN

    source = metadata.get("source", "unknown")
    confidence = _coerce_confidence(metadata.get("confidence"))
    if source == "unknown":
        return QUALITY_LOW
    if confidence < 0.35:
        return QUALITY_LOW
    if source == "inferred" or confidence < 0.75:
        return QUALITY_MEDIUM
    return QUALITY_HIGH


def _loads_json_object(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, str):
        return raw if isinstance(raw, dict) else None

    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None

    return parsed if isinstance(parsed, dict) else None


def _coerce_confidence(value: Any) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        confidence = 0.5
    return max(0.0, min(1.0, confidence))


def _urlopen_json(
    request: urllib.request.Request,
    *,
    timeout: float,
    max_retries: int,
    retry_sleep: float,
) -> dict[str, Any]:
    attempts = max(1, max_retries + 1)
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())
        except Exception as exc:
            last_exc = exc
            if attempt >= attempts - 1:
                break
            time.sleep(retry_sleep * (2 ** attempt))

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("request failed")
