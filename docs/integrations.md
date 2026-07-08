# Integration Cheatsheet

> Adapter examples for common memory stores.

The core MCT algorithm is provider-independent. Third-party provider adapters
are experimental compatibility layers until you validate them against the live
SDK/API version and metadata shape you deploy.

```python
from memory_correctness import MemoryCorrectnessCompiler
```

---

## Mem0

```python
from mem0 import MemoryClient
from memory_correctness.stores.mem0 import Mem0Store

compiler = MemoryCorrectnessCompiler(store=Mem0Store(client=MemoryClient()))
result = compiler.compile(user_id="u1", message="query")
```

## Mem0 (Self-hosted)

```python
from mem0 import Memory

m = Memory.from_config({"llm": {"provider": "openai", "config": {"model": "gpt-4o"}}})
compiler = MemoryCorrectnessCompiler(store=Mem0Store(client=m))
```

---

## Zep

```python
from zep_cloud.client import Zep
from memory_correctness.stores.zep import ZepStore

compiler = MemoryCorrectnessCompiler(store=ZepStore(client=Zep(api_key="z_...")))
```

---

## ChromaDB

```python
import chromadb
from memory_correctness.stores.chroma import ChromaStore

client = chromadb.PersistentClient(path="./chroma_data")
compiler = MemoryCorrectnessCompiler(store=ChromaStore(client=client, collection_name="memories"))
```

> ChromaDB handles embeddings internally. No `embedding_fn` needed.

---

## Qdrant

```python
from qdrant_client import QdrantClient
from memory_correctness.stores.qdrant import QdrantStore

compiler = MemoryCorrectnessCompiler(
    store=QdrantStore(
        client=QdrantClient(url="http://localhost:6333"),
        collection_name="memories",
        embedding_fn=your_embed_fn,  # text → list[float]
    )
)
```

---

## Weaviate

```python
import weaviate
from memory_correctness.stores.weaviate import WeaviateStore

client = weaviate.connect_to_local()  # or connect_to_weaviate_cloud(...)
compiler = MemoryCorrectnessCompiler(store=WeaviateStore(client=client, class_name="Memory"))
```

> Supports both Weaviate v3 and v4. Uses hybrid search (vector + BM25).

---

## Pinecone

```python
from pinecone import Pinecone
from memory_correctness.stores.pinecone import PineconeStore

index = Pinecone(api_key="pc-...").Index("memories")
compiler = MemoryCorrectnessCompiler(
    store=PineconeStore(index=index, embedding_fn=your_embed_fn)
)
```

---

## pgvector

```python
import psycopg2
from memory_correctness.stores.pgvector import PgvectorStore

conn = psycopg2.connect("postgresql://user:pass@localhost:5432/mydb")
compiler = MemoryCorrectnessCompiler(
    store=PgvectorStore(conn=conn, embedding_fn=your_embed_fn)
)
```

> Auto-creates table and indexes on first use.

---

## Supermemory

Supermemory adapter support is experimental because published SDK/API surfaces
have varied across versions. Run a live smoke test for search, add, update, and
delete before relying on this adapter in production.

```python
from memory_correctness.stores.supermemory import SupermemoryStore

compiler = MemoryCorrectnessCompiler(
    store=SupermemoryStore(client=supermemory_client)
)
```

---

## LangChain + Any Provider

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

llm = ChatOpenAI(model="gpt-4o")

# works with any configured MemoryStore adapter.
result = compiler.compile(user_id="u1", message=query, context={"project_id": "web"})

chain = ChatPromptTemplate.from_messages([
    ("system", "You are helpful.\n\n{memory}"),
    ("human", "{query}"),
]) | llm

response = chain.invoke({"memory": result.memory_context, "query": query})
compiler.mark_success(result.selected_memory_ids)
```

---

## CrewAI

```python
# CrewAI uses ChromaDB internally
store = ChromaStore(client=crew._memory.chroma_client, collection_name="long_term_memory")
compiler = MemoryCorrectnessCompiler(store=store)

result = compiler.compile(user_id=agent.id, message=task.description)
task.context += "\n" + result.memory_context
```

---

## LlamaIndex

```python
from llama_index.core.schema import NodeWithScore, TextNode

result = compiler.compile(user_id="u1", message=query.query_str)
nodes = [
    NodeWithScore(node=TextNode(text=m.text, id_=m.id), score=1.0)
    for m in result.selected
]
```

---

## Raw OpenAI SDK

```python
import openai

result = compiler.compile(user_id="u1", message=user_msg)
response = openai.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": f"User context:\n{result.memory_context}"},
        {"role": "user", "content": user_msg},
    ],
)
compiler.mark_success(result.selected_memory_ids)
```

---

## Install

```bash
pip install memory-correctness                          # core
pip install "memory-correctness[mem0]"                   # + Mem0
pip install "memory-correctness[chroma]"                 # + ChromaDB
pip install "memory-correctness[qdrant]"                 # + Qdrant
pip install "memory-correctness[weaviate]"               # + Weaviate
pip install "memory-correctness[pinecone]"               # + Pinecone
pip install "memory-correctness[pgvector]"               # + pgvector
pip install "memory-correctness[zep]"                    # + Zep
pip install "memory-correctness[postgres]"               # + Postgres sidecar
pip install "memory-correctness[all]"                    # everything
```

---

## Quick Reference

| Provider | Store Class | Needs `embedding_fn`? | Install extra | Status |
|----------|------------|----------------------|---------------|--------|
| Mem0 | `Mem0Store` | No | `mem0` | Experimental adapter |
| Zep | `ZepStore` | No | `zep` | Experimental adapter |
| Supermemory | `SupermemoryStore` | No | — | Experimental adapter |
| ChromaDB | `ChromaStore` | No | `chroma` | Experimental adapter |
| Qdrant | `QdrantStore` | **Yes** | `qdrant` | Experimental adapter |
| Weaviate | `WeaviateStore` | No | `weaviate` | Experimental adapter |
| Pinecone | `PineconeStore` | **Yes** | `pinecone` | Experimental adapter |
| pgvector | `PgvectorStore` | **Yes** | `pgvector` | Experimental adapter |
| DictStore | `DictStore` | No | — | Test/demo store |

| Sidecar | When | Setup |
|---------|------|-------|
| SQLite (default) | Local dev | Automatic — `memory-correctness.db` |
| Postgres | Production | `sidecar=PostgresSidecar(dsn=...)` |
