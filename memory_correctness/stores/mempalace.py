"""MemPalace (ChromaDB-based) memory store adapter."""
import os
import uuid
from typing import Any
from memory_correctness.stores.base import MemoryStore

class MemPalaceStore(MemoryStore):
    name = "mempalace"

    def __init__(self, palace_path: str | None = None) -> None:
        from mempalace.palace import get_collection
        self.palace_path = palace_path or os.getcwd()
        self.coll = get_collection(self.palace_path)

    def search(
        self,
        user_id: str,
        query: str,
        limit: int = 80,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        # Using ChromaDB query format
        
        where_clause = {"user_id": user_id}
        
        results = self.coll.query(
            query_texts=[query],
            n_results=limit,
            where=where_clause
        )

        output = []
        if not results.get("documents") or len(results["documents"]) == 0:
            return output
            
        docs = results["documents"][0]
        metadatas = results["metadatas"][0]
        ids = results["ids"][0]
        distances = results.get("distances", [[]])[0]

        for i in range(len(docs)):
            output.append({
                "id": ids[i],
                "text": docs[i],
                "score": 1.0 - distances[i] if i < len(distances) else 1.0,
                "metadata": metadatas[i] if metadatas else {},
            })
            
        return output

    def add(
        self,
        user_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        mem_id = uuid.uuid4().hex
        
        meta = metadata or {}
        meta["user_id"] = user_id
        
        self.coll.add(
            documents=[text],
            metadatas=[meta],
            ids=[mem_id]
        )
        return {"id": mem_id, "status": "success"}

    def update(self, memory_id: str, metadata: dict[str, Any]) -> dict[str, Any]:
        return {"memory_id": memory_id, "status": "unsupported"}

    def delete(self, memory_id: str) -> dict[str, Any]:
        self.coll.delete(ids=[memory_id])
        return {"memory_id": memory_id, "status": "success"}
