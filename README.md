# memory-correctness

**Post-retrieval correctness layer for AI agent memory.**

Memory providers retrieve candidate memories.
`memory-correctness` decides which memories are current, scoped, non-contradicted, high-authority, and useful enough to enter the LLM context.

It works with **Mem0**, **Zep**, **Supermemory**, **LangGraph**, **Qdrant**, **pgvector**, or your own memory store.

```
Memory backend retrieves candidate memories
        ↓
memory-correctness validates, suppresses, scores, and packs memories
        ↓
Only correct memories enter the LLM context
```

**One-line pitch:** *Prevent agents from using the wrong memory.*

---

## Why

Memory providers answer: *"Which memories are relevant to this query?"*

Agent correctness needs: *"Which retrieved memories are correct enough to influence this LLM response right now?"*

A memory can be semantically relevant and still wrong — stale, contradicted, expired, wrong-scope, low-authority, or previously failed.

## Install

```bash
pip install memory-correctness
```

With optional providers:

```bash
pip install "memory-correctness[mem0]"
pip install "memory-correctness[postgres]"
pip install "memory-correctness[openai]"   # for LLM metadata extraction
pip install "memory-correctness[all]"      # everything
```

## Quick Start

```python
from memory_correctness import MemoryCorrectnessCompiler
from memory_correctness.stores.dict_store import DictStore
from memory_correctness.sidecar.sqlite import SQLiteSidecar

# Your memories (normally from Mem0, Zep, etc.)
memories = [
    {"id": "old", "text": "User prefers detailed explanations.", "score": 0.91,
     "metadata": {"subject": "user.style", "predicate": "prefers", "object": "detailed",
                  "source": "explicit_user_statement", "scope": {"user_id": "u1"}}},
    {"id": "new", "text": "User now prefers short technical answers.", "score": 0.86,
     "metadata": {"subject": "user.style", "predicate": "prefers", "object": "short",
                  "source": "explicit_user_correction", "scope": {"user_id": "u1"}}},
]

store = DictStore(memories=memories)
sidecar = SQLiteSidecar(":memory:")
compiler = MemoryCorrectnessCompiler(store=store, sidecar=sidecar)

result = compiler.compile(
    user_id="u1",
    message="Explain the architecture.",
    context={"project_id": "myproject", "domain": "tech", "token_budget": 700},
)

print(result.memory_context)   # Only the correct memory
print(result.debug)            # Full transparency
```

**Result:** `mem_old` is suppressed (conflict lost). Only `mem_new` enters the LLM context.

## With Mem0

```python
from mem0 import MemoryClient
from memory_correctness import MemoryCorrectnessCompiler
from memory_correctness.stores.mem0 import Mem0Store

client = MemoryClient(api_key="...")
store = Mem0Store(client=client)
compiler = MemoryCorrectnessCompiler(store=store)

result = compiler.compile(user_id="u1", message="How should I deploy?")
```

## Architecture

```
┌─────────────────────┐
│ User Message         │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Memory Backend       │  ← Mem0 / Zep / Supermemory / custom
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Normalize Memory     │  ← Unified Memory model
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Hydrate Sidecar Meta │  ← SQLite/Postgres correctness metadata
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Hard Gates           │  ← Block/protect/demote (structured)
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Conflict Resolver    │  ← Two-tier: structural + semantic
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Correctness Scorer   │  ← Two-phase: quality × penalty
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Context Packer (MMR) │  ← Diversity-aware selection
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ LLM Context          │
└─────────────────────┘
```

## Research-Grade Algorithms

| Algorithm | Approach | Research Basis |
|-----------|----------|----------------|
| **Conflict Resolution** | Two-tier: structural + semantic (n-gram Jaccard) with additive predicate taxonomy | AGM belief revision |
| **Correctness Scoring** | Normalized base score (Σw=1.0) × multiplicative penalty decay | BM25F field normalization |
| **Staleness** | Exponential decay with kind-specific half-lives | Ebbinghaus forgetting curve |
| **Context Packing** | MMR-based iterative selection (λ=0.7) | Carbonell & Goldstein 1998 |
| **Usage Score** | Beta-Binomial Bayesian posterior Beta(1+s, 1+f) | Bayesian A/B testing |
| **Authority Score** | Log-linear model with sigmoid calibration | Maximum entropy models |
| **Hard Gates** | Structured GateResult with `demote` action | Fuzzy membership functions |
| **Evidence Scoring** | Evidence chain scoring with type weights × recency | Trust propagation |
| **Freshness** | Hyperbolic time discount: 1/(1 + age/ref) | Temporal knowledge graphs |

## API Reference

### `compiler.compile(user_id, message, context)`

Run the full correctness pipeline. Returns `CompileResult`:
- `memory_context: str` — rendered text for the LLM
- `selected: list[Memory]` — selected memories
- `suppressed: list[dict]` — suppressed memories with reasons
- `debug: dict` — full pipeline statistics

### `compiler.add_memory(user_id, text, context, metadata)`

Add a memory with optional LLM metadata extraction.

### `compiler.observe_feedback(user_id, feedback, used_memory_ids)`

Process a user correction. Supersedes conflicting memories.

### `compiler.mark_success(memory_ids)` / `mark_failure(memory_ids)`

Bayesian feedback: increment success/failure counts.

### `compiler.backfill(user_id, limit)`

Batch-hydrate metadata for existing memories.

## Debug Output

Every compile returns full transparency:

```json
{
  "selected": [
    {"memory_id": "mem_2", "text": "User prefers short answers.", "kind": "correction"}
  ],
  "suppressed": [
    {"memory_id": "mem_1", "reason": "conflict_lost", "winner": "mem_2"},
    {"memory_id": "mem_3", "reason": "wrong_domain"}
  ],
  "stats": {
    "raw_count": 18,
    "selected_count": 3,
    "suppressed_count": 15,
    "token_budget": 700
  }
}
```


## Supported Providers

| Provider | Adapter | Install |
|----------|---------|---------|
| Mem0 | `memory_correctness.stores.mem0.Mem0Store` | `pip install "memory-correctness[mem0]"` |
| Zep | `memory_correctness.stores.zep.ZepStore` | `pip install "memory-correctness[zep]"` |
| Supermemory | `memory_correctness.stores.supermemory.SupermemoryStore` | `pip install memory-correctness` |
| Qdrant | `memory_correctness.stores.qdrant.QdrantStore` | `pip install "memory-correctness[qdrant]"` |
| ChromaDB | `memory_correctness.stores.chroma.ChromaStore` | `pip install "memory-correctness[chroma]"` |
| Weaviate | `memory_correctness.stores.weaviate.WeaviateStore` | `pip install "memory-correctness[weaviate]"` |
| Pinecone | `memory_correctness.stores.pinecone.PineconeStore` | `pip install "memory-correctness[pinecone]"` |
| pgvector | `memory_correctness.stores.pgvector.PgvectorStore` | `pip install "memory-correctness[pgvector]"` |
| Custom | Extend `MemoryStore` base class | `pip install memory-correctness` |
| DictStore | `memory_correctness.stores.dict_store.DictStore` | Built-in (testing) |

## License

MIT
