# Integration Cheatsheet

> One import. One function call. Every provider.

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

# works with ANY store from above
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

## Managed Service (Enqueue AI)

```python
# Just add a key — everything else stays the same
compiler = MemoryCorrectnessCompiler(
    key="sk-...",  # or set ENQUEUE_API_KEY env var
    store=Mem0Store(client=mem0),
)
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

| Provider | Store Class | Needs `embedding_fn`? | Install extra |
|----------|------------|----------------------|---------------|
| Mem0 | `Mem0Store` | No | `mem0` |
| Zep | `ZepStore` | No | `zep` |
| Supermemory | `SupermemoryStore` | No | — |
| ChromaDB | `ChromaStore` | No | `chroma` |
| Qdrant | `QdrantStore` | **Yes** | `qdrant` |
| Weaviate | `WeaviateStore` | No | `weaviate` |
| Pinecone | `PineconeStore` | **Yes** | `pinecone` |
| pgvector | `PgvectorStore` | **Yes** | `pgvector` |
| DictStore | `DictStore` | No | — |

| Sidecar | When | Setup |
|---------|------|-------|
| SQLite (default) | Local dev | Automatic — `memory-correctness.db` |
| Remote | Managed | Pass `key="sk-..."` |
| Postgres | Production | `sidecar=PostgresSidecar(dsn=...)` |
