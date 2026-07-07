"""Weaviate vector database adapter.

Requires: pip install weaviate-client
"""
from __future__ import annotations

import uuid
from typing import Any

from memory_correctness.stores.base import MemoryStore


class WeaviateStore(MemoryStore):
    """Adapter for Weaviate — AI-native vector database.

    Supports both Weaviate v3 and v4 clients. Uses hybrid search
    (vector + BM25) when available for better retrieval.

    Args:
        client: An initialized Weaviate client.
        class_name: The Weaviate class/collection name for memories.
    """

    name = "weaviate"

    def __init__(
        self,
        client: Any,
        class_name: str = "Memory",
    ) -> None:
        self.client = client
        self.class_name = class_name

    def search(
        self,
        user_id: str,
        query: str,
        limit: int = 80,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        # Try v4 API first, fall back to v3
        try:
            return self._search_v4(user_id, query, limit, filters)
        except (AttributeError, TypeError):
            return self._search_v3(user_id, query, limit, filters)

    def _search_v4(
        self,
        user_id: str,
        query: str,
        limit: int,
        filters: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        """Search using Weaviate v4 collections API."""
        import weaviate.classes.query as wq

        collection = self.client.collections.get(self.class_name)

        response = collection.query.hybrid(
            query=query,
            limit=limit,
            filters=wq.Filter.by_property("user_id").equal(user_id),
            return_metadata=wq.MetadataQuery(score=True),
        )

        output = []
        for obj in response.objects:
            props = obj.properties or {}
            meta = _decode_metadata_json(props.get("metadata_json", "{}"))
            output.append({
                "id": str(obj.uuid),
                "text": props.get("text", ""),
                "score": obj.metadata.score if obj.metadata else 0.5,
                "metadata": meta,
            })
        return output

    def _search_v3(
        self,
        user_id: str,
        query: str,
        limit: int,
        filters: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        """Search using Weaviate v3 GraphQL API."""
        where_filter = {
            "path": ["user_id"],
            "operator": "Equal",
            "valueText": user_id,
        }

        result = (
            self.client.query.get(
                self.class_name, ["text", "user_id", "metadata_json"]
            )
            .with_hybrid(query=query)
            .with_where(where_filter)
            .with_limit(limit)
            .with_additional(["id", "score"])
            .do()
        )

        data = result.get("data", {}).get("Get", {}).get(self.class_name, [])

        output = []
        for item in data:
            additional = item.get("_additional", {})
            meta_json = item.get("metadata_json", "{}")

            output.append({
                "id": additional.get("id", ""),
                "text": item.get("text", ""),
                "score": float(additional.get("score", 0.5)),
                "metadata": _decode_metadata_json(meta_json),
            })
        return output

    def add(
        self,
        user_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        import json

        mem_id = uuid.uuid4().hex

        properties = {
            "text": text,
            "user_id": user_id,
            "metadata_json": json.dumps(metadata or {}),
        }

        # Try v4 first
        try:
            collection = self.client.collections.get(self.class_name)
            result_id = collection.data.insert(
                properties=properties,
                uuid=mem_id,
            )
            return {"id": str(result_id), "text": text}
        except (AttributeError, TypeError):
            pass

        # v3 fallback
        result_id = self.client.data_object.create(
            data_object=properties,
            class_name=self.class_name,
            uuid=mem_id,
        )
        return {"id": str(result_id), "text": text}

    def update(
        self, memory_id: str, metadata: dict[str, Any]
    ) -> dict[str, Any]:
        import json

        # Try v4 first
        try:
            collection = self.client.collections.get(self.class_name)
            collection.data.update(
                uuid=memory_id,
                properties={"metadata_json": json.dumps(metadata)},
            )
            return {"memory_id": memory_id, "updated": True}
        except (AttributeError, TypeError):
            pass

        # v3 fallback
        self.client.data_object.update(
            data_object={"metadata_json": json.dumps(metadata)},
            class_name=self.class_name,
            uuid=memory_id,
        )
        return {"memory_id": memory_id, "updated": True}

    def delete(self, memory_id: str) -> dict[str, Any]:
        # Try v4 first
        try:
            collection = self.client.collections.get(self.class_name)
            collection.data.delete_by_id(memory_id)
            return {"memory_id": memory_id, "deleted": True}
        except (AttributeError, TypeError):
            pass

        # v3 fallback
        self.client.data_object.delete(
            uuid=memory_id,
            class_name=self.class_name,
        )
        return {"memory_id": memory_id, "deleted": True}


def _decode_metadata_json(value: Any) -> dict[str, Any]:
    import json

    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return {}

    try:
        decoded = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return {}

    return decoded if isinstance(decoded, dict) else {}
