"""pgvector (PostgreSQL vector extension) adapter.

Requires: pip install psycopg2-binary pgvector
"""
from __future__ import annotations

import json
import uuid
from typing import Any

from memory_correctness.stores.base import MemoryStore


class PgvectorStore(MemoryStore):
    """Adapter for pgvector — PostgreSQL with vector similarity search.

    Expects a table with at least:
        id TEXT PRIMARY KEY,
        user_id TEXT,
        text TEXT,
        embedding VECTOR(dim),
        metadata JSONB

    Args:
        conn: A psycopg2 connection.
        table_name: Name of the memories table.
        embedding_fn: Callable that converts text → list[float].
        embedding_dim: Dimension of embedding vectors.
    """

    name = "pgvector"

    def __init__(
        self,
        conn: Any,
        table_name: str = "memories",
        embedding_fn: Any = None,
        embedding_dim: int = 1536,
    ) -> None:
        self.conn = conn
        self.table_name = table_name
        import re
        if not re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', table_name):
            raise ValueError(f"Invalid table name: {table_name!r}")
        self.embedding_fn = embedding_fn
        self.embedding_dim = embedding_dim
        self._ensure_table()

    def _ensure_table(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS {self.table_name} (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    embedding VECTOR({self.embedding_dim}),
                    metadata JSONB DEFAULT '{{}}'::jsonb,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                )
            """)
            cur.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_{self.table_name}_user
                ON {self.table_name}(user_id)
            """)
        self.conn.commit()

    def search(
        self,
        user_id: str,
        query: str,
        limit: int = 80,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if not self.embedding_fn:
            raise ValueError(
                "embedding_fn is required for PgvectorStore.search()"
            )

        query_vector = self.embedding_fn(query)
        vector_str = "[" + ",".join(str(v) for v in query_vector) + "]"

        query_sql = f"""
            SELECT id, text, metadata, created_at,
                   1 - (embedding <=> %s::vector) AS score
            FROM {self.table_name}
            WHERE user_id = %s
        """
        params: list[Any] = [vector_str, user_id]

        if filters:
            query_sql += " AND metadata @> %s::jsonb"
            params.append(json.dumps(filters))

        query_sql += f"""
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        params.extend([vector_str, limit])

        with self.conn.cursor() as cur:
            cur.execute(query_sql, params)
            rows = cur.fetchall()
            columns = [desc[0] for desc in cur.description]

        output = []
        for row in rows:
            row_dict = dict(zip(columns, row))
            meta = row_dict.get("metadata", {})
            if isinstance(meta, str):
                meta = json.loads(meta)

            output.append({
                "id": row_dict["id"],
                "text": row_dict["text"],
                "score": float(row_dict.get("score", 0.5)),
                "metadata": meta,
                "created_at": row_dict.get("created_at"),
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
                "embedding_fn is required for PgvectorStore.add()"
            )

        mem_id = f"pgv_{uuid.uuid4().hex[:12]}"
        vector = self.embedding_fn(text)
        vector_str = "[" + ",".join(str(v) for v in vector) + "]"
        meta_json = json.dumps(metadata or {})

        with self.conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO {self.table_name} (id, user_id, text, embedding, metadata)
                VALUES (%s, %s, %s, %s::vector, %s::jsonb)
                ON CONFLICT (id) DO UPDATE SET
                    text = EXCLUDED.text,
                    embedding = EXCLUDED.embedding,
                    metadata = EXCLUDED.metadata
                """,
                (mem_id, user_id, text, vector_str, meta_json),
            )
        self.conn.commit()
        return {"id": mem_id, "text": text}

    def update(
        self, memory_id: str, metadata: dict[str, Any]
    ) -> dict[str, Any]:
        meta_json = json.dumps(metadata)
        with self.conn.cursor() as cur:
            cur.execute(
                f"""
                UPDATE {self.table_name}
                SET metadata = metadata || %s::jsonb
                WHERE id = %s
                """,
                (meta_json, memory_id),
            )
        self.conn.commit()
        return {"memory_id": memory_id, "updated": True}

    def delete(self, memory_id: str) -> dict[str, Any]:
        with self.conn.cursor() as cur:
            cur.execute(
                f"DELETE FROM {self.table_name} WHERE id = %s",
                (memory_id,),
            )
        self.conn.commit()
        return {"memory_id": memory_id, "deleted": True}
