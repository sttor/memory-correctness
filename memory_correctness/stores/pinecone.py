"""Pinecone managed vector database adapter.

Requires: pip install pinecone
"""
from __future__ import annotations

import uuid
from typing import Any

from memory_correctness.stores.base import MemoryStore


class PineconeStore(MemoryStore):
    """Adapter for Pinecone — managed vector database.

    Args:
        index: An initialized Pinecone ``Index`` object.
        embedding_fn: Callable that converts text → list[float].
        namespace: Pinecone namespace to use (optional).
    """

    name = "pinecone"

    def __init__(
        self,
        index: Any,
        embedding_fn: Any = None,
        namespace: str = "",
    ) -> None:
        self.index = index
        self.embedding_fn = embedding_fn
        self.namespace = namespace

    def search(
        self,
        user_id: str,
        query: str,
        limit: int = 80,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if not self.embedding_fn:
            raise ValueError(
                "embedding_fn is required for PineconeStore.search()"
            )

        query_vector = self.embedding_fn(query)

        metadata_filter = {"user_id": {"$eq": user_id}}
        if filters:
            for key, value in filters.items():
                metadata_filter[key] = {"$eq": value}

        results = self.index.query(
            vector=query_vector,
            top_k=limit,
            filter=metadata_filter,
            include_metadata=True,
            namespace=self.namespace,
        )

        output = []
        for match in results.get("matches", []):
            meta = match.get("metadata", {})
            output.append({
                "id": match["id"],
                "text": meta.get("text", ""),
                "score": float(match.get("score", 0.5)),
                "metadata": {
                    k: v
                    for k, v in meta.items()
                    if k not in ("text", "user_id")
                },
            })
        return output

    def add(
        self,
        user_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.embedding_fn:
            raise ValueError(
                "embedding_fn is required for PineconeStore.add()"
            )

        mem_id = f"pin_{uuid.uuid4().hex[:12]}"
        vector = self.embedding_fn(text)

        meta = {
            "text": text,
            "user_id": user_id,
            **(metadata or {}),
        }

        # Pinecone metadata values must be str, int, float, bool, or list of str
        flat_meta = _flatten_for_pinecone(meta)

        self.index.upsert(
            vectors=[(mem_id, vector, flat_meta)],
            namespace=self.namespace,
        )
        return {"id": mem_id, "text": text}

    def update(
        self, memory_id: str, metadata: dict[str, Any]
    ) -> dict[str, Any]:
        flat_meta = _flatten_for_pinecone(metadata)

        self.index.update(
            id=memory_id,
            set_metadata=flat_meta,
            namespace=self.namespace,
        )
        return {"memory_id": memory_id, "updated": True}

    def delete(self, memory_id: str) -> dict[str, Any]:
        self.index.delete(
            ids=[memory_id],
            namespace=self.namespace,
        )
        return {"memory_id": memory_id, "deleted": True}


def _flatten_for_pinecone(meta: dict[str, Any]) -> dict[str, Any]:
    """Flatten metadata for Pinecone compatibility.

    Pinecone supports: str, int, float, bool, list[str].
    Nested dicts/complex lists are JSON-serialized to strings.
    """
    import json

    flat: dict[str, Any] = {}
    for key, value in meta.items():
        if isinstance(value, (str, int, float, bool)):
            flat[key] = value
        elif isinstance(value, list) and all(isinstance(v, str) for v in value):
            flat[key] = value
        elif value is None:
            flat[key] = ""
        else:
            flat[key] = json.dumps(value)
    return flat
