"""In-memory dictionary-based store for testing and examples.

No external dependencies required.
"""
from __future__ import annotations

import uuid
from typing import Any

from memory_correctness.stores.base import MemoryStore


class DictStore(MemoryStore):
    """In-memory dictionary-based memory store.

    Stores memories in a plain dict.  Useful for testing and examples
    where no real memory provider is available.

    Search uses simple substring matching (no vector similarity).
    The score is set from the pre-loaded data or defaults to 0.5.
    """

    name = "dict"

    def __init__(self, memories: list[dict[str, Any]] | None = None) -> None:
        self._memories: dict[str, dict[str, Any]] = {}
        for mem in memories or []:
            mid = mem.get("id") or f"dict_{uuid.uuid4().hex[:8]}"
            mem["id"] = mid
            self._memories[mid] = mem

    def search(
        self,
        user_id: str,
        query: str,
        limit: int = 80,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        results = []
        query_lower = query.lower()

        for mem in self._memories.values():
            text = (
                mem.get("text")
                or mem.get("memory")
                or mem.get("fact")
                or mem.get("content")
                or ""
            )
            score = mem.get("score", 0.5)
            if query_lower and query_lower in text.lower():
                score = max(score, 0.7)
            results.append({
                "id": mem["id"],
                "text": text,
                "score": score,
                "metadata": mem.get("metadata", {}),
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:limit]

    def add(self, user_id: str, text: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        mid = f"dict_{uuid.uuid4().hex[:8]}"
        mem = {"id": mid, "text": text, "score": 0.5, "metadata": metadata or {}}
        self._memories[mid] = mem
        return mem

    def update(self, memory_id: str, metadata: dict[str, Any]) -> dict[str, Any]:
        if memory_id in self._memories:
            self._memories[memory_id].setdefault("metadata", {}).update(metadata)
        return {"memory_id": memory_id, "updated": memory_id in self._memories}

    def delete(self, memory_id: str) -> dict[str, Any]:
        removed = self._memories.pop(memory_id, None)
        return {"memory_id": memory_id, "deleted": removed is not None}
