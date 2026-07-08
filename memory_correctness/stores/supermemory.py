"""Supermemory provider adapter."""
from __future__ import annotations

from typing import Any

from memory_correctness.stores.base import MemoryStore


class SupermemoryStore(MemoryStore):
    """Experimental adapter for the Supermemory provider."""

    name = "supermemory"

    def __init__(self, client: Any) -> None:
        self.client = client

    def search(
        self,
        user_id: str,
        query: str,
        limit: int = 80,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        kwargs = {
            "q": query,
            "limit": limit,
            "container_tags": [user_id],
        }
        if filters:
            kwargs["filters"] = filters
        response = self._search_documents(**kwargs)

        output = []
        results = getattr(response, "results", []) if not isinstance(response, dict) else response.get("results", [])
        
        for item in results:
            if isinstance(item, dict):
                content = item.get("content") or item.get("text")
                if not content and "chunks" in item:
                    content = " ".join([c.get("content", "") for c in item.get("chunks", [])])
                item_id = item.get("document_id") or item.get("documentId") or item.get("id")
                output.append({
                    "id": item_id,
                    "text": content,
                    "score": item.get("score", 0.5),
                    "metadata": item.get("metadata", {}),
                    "created_at": item.get("created_at") or item.get("createdAt"),
                    "updated_at": item.get("updated_at") or item.get("updatedAt"),
                })
            else:
                content = getattr(item, "content", None) or getattr(item, "text", None)
                if not content and hasattr(item, "chunks") and item.chunks:
                    try:
                        content = " ".join([getattr(c, "content", "") or (c.get("content", "") if isinstance(c, dict) else "") for c in item.chunks])
                    except (AttributeError, TypeError):
                        pass
                item_id = getattr(item, "document_id", None) or getattr(item, "documentId", None) or getattr(item, "id", None)
                output.append({
                    "id": item_id,
                    "text": content or "",
                    "score": getattr(item, "score", 0.5),
                    "metadata": getattr(item, "metadata", {}),
                    "created_at": getattr(item, "created_at", None) or getattr(item, "createdAt", None),
                    "updated_at": getattr(item, "updated_at", None) or getattr(item, "updatedAt", None),
                })
        return output

    def _search_documents(self, **kwargs: Any) -> Any:
        search = self.client.search
        documents = getattr(search, "documents", None)
        if callable(documents):
            return documents(**kwargs)

        execute = getattr(search, "execute", None)
        if callable(execute):
            return execute(**kwargs)

        if callable(search):
            return search(**kwargs)

        raise AttributeError("Supermemory client does not expose a supported search method")

    def add(self, user_id: str, text: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = self.client.add(content=text, container_tags=[user_id], metadata=metadata or {})
        item_id = getattr(resp, "id", None) or (resp.get("id") if isinstance(resp, dict) else None)
        return {
            "id": item_id,
            "status": getattr(resp, "status", None) or (resp.get("status") if isinstance(resp, dict) else None),
        }

    def update(self, memory_id: str, metadata: dict[str, Any]) -> dict[str, Any]:
        documents = getattr(self.client, "documents", None)
        update = getattr(documents, "update", None)
        if callable(update):
            return update(memory_id, metadata=metadata)
        return {"memory_id": memory_id, "note": "Use sidecar for correctness metadata if provider update is limited."}

    def delete(self, memory_id: str) -> dict[str, Any]:
        """Delete a memory.
        
        Note: The Supermemory API has an inconsistent surface. Some versions
        use `client.memories.delete`, others might use `client.delete`.
        """
        try:
            return self.client.documents.delete(doc_id=memory_id)
        except AttributeError:
            try:
                return self.client.memories.delete(id=memory_id)
            except AttributeError:
                pass
            if hasattr(self.client, "delete"):
                return self.client.delete(id=memory_id)
            raise
