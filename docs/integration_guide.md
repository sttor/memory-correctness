# Integration Guide: memory-correctness with Agent Frameworks

## The Problem

Every agent framework has the same gap:

```
Memory Provider returns relevant memories → ??? → LLM gets the memories
```

That `???` is where **wrong memories leak in** — stale, contradicted, expired, wrong-scope.

`memory-correctness` fills that gap with **one function call**.

---

## How Mem0 is Used Today (Without memory-correctness)

### Mem0 + LangChain (Standard)

```python
from mem0 import MemoryClient
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

mem0 = MemoryClient(api_key="...")
llm = ChatOpenAI(model="gpt-4o")

def chat(user_message: str, user_id: str = "raushan"):
    # 1. Search Mem0 for relevant memories
    memories = mem0.search(query=user_message, user_id=user_id)

    # 2. Format memories as text
    memory_text = "\n".join(m["memory"] for m in memories)

    # 3. Build prompt and call LLM
    prompt = ChatPromptTemplate.from_messages([
        ("system", f"You know this about the user:\n{memory_text}"),
        ("human", "{message}"),
    ])
    response = (prompt | llm).invoke({"message": user_message})

    # 4. Store new memories from the conversation
    mem0.add(
        messages=[
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": response.content},
        ],
        user_id=user_id,
    )
    return response
```

### What Goes Wrong

```
User in January:  "I prefer Python for backend work"
User in June:     "I've switched to Go for all backend projects"
User in July:     "What language should I use for the new API?"

Mem0 returns BOTH memories (both are semantically relevant):
  → "I prefer Python for backend work"     (score: 0.91)
  → "I've switched to Go for all backend"  (score: 0.88)

LLM sees BOTH → confused response or picks the wrong one.
```

This happens because Mem0 answers: *"What memories are relevant?"*
But the agent needs: *"What memories are correct right now?"*

---

## How memory-correctness Fixes This

### Mem0 + memory-correctness + LangChain

```python
from mem0 import MemoryClient
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from memory_correctness import MemoryCorrectnessCompiler
from memory_correctness.stores.mem0 import Mem0Store
from memory_correctness.sidecar.sqlite import SQLiteSidecar

# Setup (once)
mem0 = MemoryClient(api_key="...")
compiler = MemoryCorrectnessCompiler(
    store=Mem0Store(client=mem0),
    sidecar=SQLiteSidecar("correctness.db"),
)
llm = ChatOpenAI(model="gpt-4o")

def chat(user_message: str, user_id: str = "raushan"):
    # 1. Compile correct memories (ONE line replaces search + format)
    result = compiler.compile(
        user_id=user_id,
        message=user_message,
        context={"project_id": "api", "domain": "backend"},
    )

    # 2. Build prompt with ONLY correct memories
    prompt = ChatPromptTemplate.from_messages([
        ("system", f"You know this about the user:\n{result.memory_context}"),
        ("human", "{message}"),
    ])
    response = (prompt | llm).invoke({"message": user_message})

    # 3. Feedback loop — tell the system these memories worked
    compiler.mark_success(result.selected_memory_ids)

    return response
```

### What Happens Now

```
User asks: "What language should I use for the new API?"

Mem0 returns both memories (same as before)

memory-correctness pipeline:
  ✓ "Switched to Go" — SELECTED (correction, higher authority)
  ✗ "Prefer Python"  — SUPPRESSED (conflict lost, older, lower authority)

LLM sees only: "User switched to Go for all backend projects"
→ Clean, correct response.
```

---

## Framework Integration Patterns

### Pattern 1: Prompt Injection (Simplest — Works Everywhere)

Works with: **LangChain, LlamaIndex, CrewAI, AutoGen, Haystack, or raw OpenAI**

```python
# Before your LLM call, add ONE line:
result = compiler.compile(user_id="u1", message=query, context={...})

# Inject into your system prompt:
system_prompt = f"You are helpful.\n\n{result.memory_context}"

# After the response:
compiler.mark_success(result.selected_memory_ids)
```

This works because `result.memory_context` is just a string. It fits into any framework.

### Pattern 2: LangChain Custom Retriever

```python
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from pydantic import Field

class CorrectMemoryRetriever(BaseRetriever):
    """LangChain retriever that returns only correct memories."""

    compiler: MemoryCorrectnessCompiler = Field(...)
    user_id: str = Field(...)
    context: dict = Field(default_factory=dict)

    def _get_relevant_documents(self, query: str) -> list[Document]:
        result = self.compiler.compile(
            user_id=self.user_id,
            message=query,
            context=self.context,
        )
        return [
            Document(
                page_content=mem.text,
                metadata={"id": mem.id, "kind": mem.kind},
            )
            for mem in result.selected
        ]

# Use like any retriever:
retriever = CorrectMemoryRetriever(
    compiler=compiler, user_id="raushan", context={"project_id": "api"}
)

# Works with any LangChain chain:
from langchain.chains import RetrievalQA
chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
chain.invoke("What language should I use?")
```

### Pattern 3: CrewAI

```python
from crewai import Agent, Task, Crew

# CrewAI uses ChromaDB internally for long-term memory.
# Wrap its Chroma collection with memory-correctness:

from memory_correctness import MemoryCorrectnessCompiler
from memory_correctness.stores.chroma import ChromaStore
from memory_correctness.sidecar.sqlite import SQLiteSidecar

store = ChromaStore(
    client=crew._memory.chroma_client,
    collection_name="long_term_memory",
)
compiler = MemoryCorrectnessCompiler(store=store, sidecar=SQLiteSidecar("crew.db"))

# Before each task, compile correct memories:
class CorrectMemoryAgent(Agent):
    def execute_task(self, task):
        result = compiler.compile(
            user_id=self.id,
            message=task.description,
            context={"project_id": task.project},
        )
        task.context += "\n" + result.memory_context
        return super().execute_task(task)
```

### Pattern 4: LlamaIndex

```python
from llama_index.core import VectorStoreIndex
from llama_index.core.retrievers import BaseRetriever

class CorrectMemoryRetriever(BaseRetriever):
    def __init__(self, compiler, user_id, context=None):
        self.compiler = compiler
        self.user_id = user_id
        self.context = context or {}

    def _retrieve(self, query_bundle):
        from llama_index.core.schema import NodeWithScore, TextNode

        result = self.compiler.compile(
            user_id=self.user_id,
            message=query_bundle.query_str,
            context=self.context,
        )
        return [
            NodeWithScore(
                node=TextNode(text=mem.text, id_=mem.id),
                score=1.0,
            )
            for mem in result.selected
        ]

# Use in a query engine:
retriever = CorrectMemoryRetriever(compiler, user_id="raushan")
query_engine = RetrieverQueryEngine(retriever=retriever)
response = query_engine.query("What language should I use?")
```

### Pattern 5: Raw OpenAI SDK (No Framework)

```python
import openai

client = openai.OpenAI()

def chat(user_message: str):
    result = compiler.compile(user_id="raushan", message=user_message)

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": f"User context:\n{result.memory_context}"},
            {"role": "user", "content": user_message},
        ],
    )

    compiler.mark_success(result.selected_memory_ids)
    return response.choices[0].message.content
```

---

## Side-by-Side Comparison

| | Without memory-correctness | With memory-correctness |
|--|---------------------------|------------------------|
| **Mem0 returns** | All 5 similar memories | All 5 similar memories |
| **LLM receives** | All 5 (including wrong ones) | Only 2 correct ones |
| **Stale memory** | Included | Suppressed (staleness penalty) |
| **Contradicted memory** | Included | Suppressed (conflict resolution) |
| **Wrong-user memory** | Included | Blocked (hard gate) |
| **Critical safety rule** | Maybe (by score) | Always (protected) |
| **Duplicate memories** | All included (waste tokens) | Deduplicated (MMR) |
| **Feedback loop** | None | Bayesian success/failure tracking |
| **LLM calls for filtering** | N/A | Zero |
| **Code change needed** | N/A | 3 lines |

---

## Configuration Options

### Sidecar (Where correctness metadata lives)

```python
# Local development
sidecar = SQLiteSidecar("correctness.db")

# Production (shared state)
sidecar = PostgresSidecar(dsn="postgresql://user:pass@host:5432/db")
```

### Memory Store (Your existing provider)

Third-party provider adapters are experimental compatibility layers. Validate
search, add, update, delete, scoping, and metadata preservation against the live
SDK/API version you deploy.

```python
# Mem0
store = Mem0Store(client=MemoryClient(api_key="..."))

# Zep
store = ZepStore(client=ZepClient(api_key="..."))

# ChromaDB (used by CrewAI)
store = ChromaStore(client=chroma_client)

# Qdrant
store = QdrantStore(client=qdrant_client, embedding_fn=embed)

# Weaviate
store = WeaviateStore(client=weaviate_client)

# Pinecone
store = PineconeStore(index=pinecone_index, embedding_fn=embed)

# pgvector
store = PgvectorStore(conn=pg_conn, embedding_fn=embed)
```

### Tuning

```python
from memory_correctness.models import CompilerConfig

config = CompilerConfig(
    score_threshold=0.15,       # lower = more memories pass, higher = stricter
    default_token_budget=700,   # max tokens for memory context
    mmr_lambda=0.7,             # 1.0 = pure relevance, 0.0 = pure diversity
    default_limit=80,           # max memories to retrieve from provider
)

compiler = MemoryCorrectnessCompiler(store=store, sidecar=sidecar, config=config)
```
