"""Zep memory provider adapter."""
from __future__ import annotations

from typing import Any

from memory_correctness.stores.base import MemoryStore


class ZepStore(MemoryStore):
    """Adapter for the Zep memory provider."""

    name = "zep"

    def __init__(self, client: Any) -> None:
        self.client = client

    def search(
        self,
        user_id: str,
        query: str,
        limit: int = 80,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        results = self.client.graph.search(
            user_id=user_id,
            query=query,
            limit=limit,
        )

        output = []
        for item in results:
            output.append({
                "id": getattr(item, "uuid", None) or getattr(item, "id", None),
                "text": getattr(item, "fact", None) or getattr(item, "content", ""),
                "score": getattr(item, "score", 0.5),
                "metadata": {
                    "source": "zep_graph",
                    "valid_at": getattr(item, "valid_at", None),
                    "expired_at": getattr(item, "expired_at", None),
                },
            })
        return output

    def add(self, user_id: str, text: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.client.graph.add(user_id=user_id, data=text, metadata=metadata or {})

    def update(self, memory_id: str, metadata: dict[str, Any]) -> dict[str, Any]:
        return {"memory_id": memory_id, "note": "Zep update may be provider-specific. Use sidecar for correctness metadata."}

    def delete(self, memory_id: str) -> dict[str, Any]:
        return {"memory_id": memory_id, "note": "Use sidecar status=deleted if provider delete is unavailable."}
