"""Qdrant vector database adapter.

Requires: pip install qdrant-client
"""
from __future__ import annotations

import uuid
from typing import Any

from memory_correctness.stores.base import MemoryStore


class QdrantStore(MemoryStore):
    """Adapter for Qdrant vector database.

    Args:
        client: An initialized ``QdrantClient`` instance.
        collection_name: Name of the Qdrant collection storing memories.
        embedding_fn: A callable that takes a string and returns a list
            of floats (the embedding vector).  Required for search and add.
    """

    name = "qdrant"

    def __init__(
        self,
        client: Any,
        collection_name: str = "memories",
        embedding_fn: Any = None,
    ) -> None:
        self.client = client
        self.collection_name = collection_name
        self.embedding_fn = embedding_fn

    def search(
        self,
        user_id: str,
        query: str,
        limit: int = 80,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        if not self.embedding_fn:
            raise ValueError(
                "embedding_fn is required for QdrantStore.search(). "
                "Pass a function that converts text to a vector."
            )

        query_vector = self.embedding_fn(query)

        # Build filter for user_id
        must_conditions = [
            FieldCondition(
                key="user_id",
                match=MatchValue(value=user_id),
            )
        ]

        # Add any extra filters
        if filters:
            for key, value in filters.items():
                must_conditions.append(
                    FieldCondition(
                        key=key,
                        match=MatchValue(value=value),
                    )
                )

        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            query_filter=Filter(must=must_conditions),
            limit=limit,
            with_payload=True,
        )

        output = []
        for point in results:
            payload = point.payload or {}
            output.append({
                "id": str(point.id),
                "text": payload.get("text", ""),
                "score": point.score,
                "metadata": {
                    k: v
                    for k, v in payload.items()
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
        from qdrant_client.models import PointStruct

        if not self.embedding_fn:
            raise ValueError(
                "embedding_fn is required for QdrantStore.add(). "
                "Pass a function that converts text to a vector."
            )

        point_id = uuid.uuid4().hex
        vector = self.embedding_fn(text)

        payload = {
            "text": text,
            "user_id": user_id,
            **(metadata or {}),
        }

        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload,
                )
            ],
        )

        return {"id": point_id, "text": text}

    def update(
        self, memory_id: str, metadata: dict[str, Any]
    ) -> dict[str, Any]:
        self.client.set_payload(
            collection_name=self.collection_name,
            payload=metadata,
            points=[memory_id],
        )
        return {"memory_id": memory_id, "updated": True}

    def delete(self, memory_id: str) -> dict[str, Any]:
        from qdrant_client.models import PointIdsList
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=PointIdsList(points=[memory_id]),
        )
        return {"memory_id": memory_id, "deleted": True}
