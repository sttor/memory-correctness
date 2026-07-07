"""ChromaDB adapter.

Requires: pip install chromadb
"""
from __future__ import annotations

import uuid
from typing import Any

from memory_correctness.stores.base import MemoryStore


class ChromaStore(MemoryStore):
    """Adapter for ChromaDB — open-source embedding database.

    ChromaDB handles embedding internally (via its configured
    embedding function), so no external ``embedding_fn`` is needed.

    Args:
        client: An initialized ``chromadb.Client`` or ``PersistentClient``.
        collection_name: Name of the Chroma collection.
    """

    name = "chroma"

    def __init__(
        self,
        client: Any,
        collection_name: str = "memories",
    ) -> None:
        self.client = client
        self.collection = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def search(
        self,
        user_id: str,
        query: str,
        limit: int = 80,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        where_filter: dict[str, Any] = {"user_id": user_id}
        if filters:
            where_filter.update(filters)

        results = self.collection.query(
            query_texts=[query],
            n_results=limit,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        output = []
        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for i, doc_id in enumerate(ids):
            # ChromaDB returns cosine distance; convert to similarity
            distance = distances[i] if i < len(distances) else 1.0
            score = max(0.0, 1.0 - distance)

            meta = metas[i] if i < len(metas) else {}

            output.append({
                "id": doc_id,
                "text": docs[i] if i < len(docs) else "",
                "score": score,
                "metadata": meta,
            })
        return output

    def add(
        self,
        user_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        mem_id = f"chr_{uuid.uuid4().hex[:12]}"

        meta = {
            "user_id": user_id,
            **(metadata or {}),
        }

        # ChromaDB doesn't support nested dicts in metadata — flatten
        flat_meta = _flatten_metadata(meta)

        self.collection.add(
            ids=[mem_id],
            documents=[text],
            metadatas=[flat_meta],
        )
        return {"id": mem_id, "text": text}

    def update(
        self, memory_id: str, metadata: dict[str, Any]
    ) -> dict[str, Any]:
        flat_meta = _flatten_metadata(metadata)

        self.collection.update(
            ids=[memory_id],
            metadatas=[flat_meta],
        )
        return {"memory_id": memory_id, "updated": True}

    def delete(self, memory_id: str) -> dict[str, Any]:
        self.collection.delete(ids=[memory_id])
        return {"memory_id": memory_id, "deleted": True}


def _flatten_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """Flatten nested dicts/lists for ChromaDB compatibility.

    ChromaDB metadata only supports str, int, float, bool values.
    Nested structures are JSON-serialized.
    """
    import json

    flat: dict[str, Any] = {}
    for key, value in meta.items():
        if isinstance(value, (dict, list)):
            flat[key] = json.dumps(value)
        elif value is None:
            flat[key] = ""
        else:
            flat[key] = value
    return flat
