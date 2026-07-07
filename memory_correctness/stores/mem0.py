"""Mem0 memory provider adapter."""
from __future__ import annotations

from typing import Any

from memory_correctness.stores.base import MemoryStore


class Mem0Store(MemoryStore):
    """Adapter for the Mem0 memory provider.

    Args:
        client: An initialized Mem0 client instance.
    """

    name = "mem0"

    def __init__(self, client: Any) -> None:
        self.client = client

    def search(
        self,
        user_id: str,
        query: str,
        limit: int = 80,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        results = self.client.search(
            query=query,
            limit=limit,
            filters={"user_id": user_id, **(filters or {})},
        )

        output = []
        # In some versions, client.search returns a dict `{"results": [...]}`
        if isinstance(results, dict) and "results" in results:
            results_list = results["results"]
        else:
            results_list = results
            
        for item in results_list:
            if isinstance(item, dict):
                output.append({
                    "id": item.get("id"),
                    "text": item.get("memory") or item.get("text"),
                    "score": item.get("score", 0.5),
                    "metadata": item.get("metadata", {}),
                })
            else:
                output.append({
                    "id": getattr(item, "id", None),
                    "text": getattr(item, "memory", None) or getattr(item, "text", ""),
                    "score": getattr(item, "score", 0.5),
                    "metadata": getattr(item, "metadata", {}),
                })
        return output

    def add(
        self,
        user_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.client.add(
            messages=text,
            user_id=user_id,
            metadata=metadata or {},
        )

    def update(self, memory_id: str, metadata: dict[str, Any]) -> dict[str, Any]:
        return self.client.update(
            memory_id=memory_id,
            data={"metadata": metadata},
        )

    def delete(self, memory_id: str) -> dict[str, Any]:
        return self.client.delete(memory_id=memory_id)
