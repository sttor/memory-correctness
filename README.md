# memory-correctness

**Post-retrieval correctness layer for AI agent memory.**

Memory providers retrieve candidate memories.
`memory-correctness` decides which memories are current, scoped, non-contradicted, high-authority, and useful enough to enter the LLM context.

The core algorithm works with any store that returns candidate memories. Built-in
adapters are available for **Mem0**, **Zep**, **Supermemory**, **Qdrant**,
**pgvector**, and other stores, but third-party provider adapters are
experimental until you validate them against your provider version and metadata
shape.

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

**Result:** `old` is suppressed (conflict lost). Only `new` enters the LLM context.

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

## With LLM Metadata Extraction

`memory-correctness` is deterministic after correctness metadata exists.
If a backend returns raw text without `subject`, `predicate`, `object`,
`scope`, and `source`, plug in an extractor on the write path or during
backfill.

```python
import os
from openai import OpenAI
from memory_correctness import MemoryCorrectnessCompiler
from memory_correctness.extraction import OpenAIExtractor
from memory_correctness.models import CompilerConfig

openai_client = OpenAI(api_key="...")
extractor = OpenAIExtractor(
    client=openai_client,
    model=os.environ["MCT_EXTRACTOR_MODEL"],
)

compiler = MemoryCorrectnessCompiler(
    store=store,
    sidecar=sidecar,
    extractor=extractor,
    config=CompilerConfig(enable_lazy_extraction=False),
)

# Preferred: extractor runs when memory is written.
compiler.add_memory(
    user_id="u1",
    text="Actually, use Postgres for this project, not Mongo.",
    context={"project_id": "checkout", "domain": "backend"},
)

# Optional: hydrate old provider memories in batch.
compiler.backfill(user_id="u1", limit=1000)
```

The extractor prompt asks the model for canonical metadata, but the prompt is
not the correctness boundary. The default path still validates and normalizes
the LLM output deterministically. If you need product-specific taxonomy repair
such as mapping internal project phrases to canonical subjects, pass an
explicit adapter:

```python
def repair_company_taxonomy(text, metadata, user_id):
    # Return metadata after company-specific subject/scope normalization.
    # Keep this narrow and test it with your own golden set.
    return metadata

compiler = MemoryCorrectnessCompiler(
    store=store,
    sidecar=sidecar,
    extractor=extractor,
    extraction_repair_adapter=repair_company_taxonomy,
)
```

For production, keep extraction off the hot read path when possible. If
`enable_lazy_extraction=True`, compile may call the extractor for retrieved
memories missing metadata. Otherwise those memories are conservatively
demoted or blocked based on risk.

## Provider Metadata Notes

Provider metadata is used when available, but most providers do not natively
return this package's full correctness schema. For best results, write
memories through `compiler.add_memory()` so correctness metadata is stored in
both the provider metadata and the sidecar.

The provider adapters are compatibility adapters, not live-provider
certifications. They are covered by unit tests and fake-client tests; run a
small live-provider smoke test before relying on a specific hosted API version
in production.

- **Mem0**: search must be scoped through `filters={"user_id": ...}`. Mem0
  returns memory text, score, metadata, categories, and timestamps; custom
  correctness metadata is available only if supplied on add or hydrated by the
  sidecar/extractor.
- **Supermemory**: user isolation is handled through `container_tags`. Metadata
  filters are supported, but container tags match exactly; store project/domain
  scope in metadata unless you intentionally shard tags.
- **pgvector/Qdrant/Pinecone/Chroma/Weaviate**: these stores can preserve
  correctness metadata, but some flatten or JSON-encode nested fields. The
  normalizer decodes JSON-encoded `scope` and `evidence`; the sidecar remains
  the source of truth for lifecycle fields.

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

## Benchmarks

Run the invariant suite:

```bash
python -m memory_correctness.evals.invariants --fail-on-regression
```

Run the correctness baseline comparison:

```bash
python -m memory_correctness.evals.baselines \
  memory_correctness/evals/datasets/comprehensive.jsonl \
  --summary-only
```

External LongMemEval, LoCoMo, and MemSyco-Bench import/conversion notes are in
[`docs/benchmarking.md`](docs/benchmarking.md).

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


## Provider Adapters

Third-party provider adapters are experimental until live-tested against the
specific SDK/API version you deploy.

| Provider | Adapter | Install | Status |
|----------|---------|---------|--------|
| Mem0 | `memory_correctness.stores.mem0.Mem0Store` | `pip install "memory-correctness[mem0]"` | Experimental adapter |
| Zep | `memory_correctness.stores.zep.ZepStore` | `pip install "memory-correctness[zep]"` | Experimental adapter |
| Supermemory | `memory_correctness.stores.supermemory.SupermemoryStore` | `pip install memory-correctness` | Experimental adapter |
| Qdrant | `memory_correctness.stores.qdrant.QdrantStore` | `pip install "memory-correctness[qdrant]"` | Experimental adapter |
| ChromaDB | `memory_correctness.stores.chroma.ChromaStore` | `pip install "memory-correctness[chroma]"` | Experimental adapter |
| Weaviate | `memory_correctness.stores.weaviate.WeaviateStore` | `pip install "memory-correctness[weaviate]"` | Experimental adapter |
| Pinecone | `memory_correctness.stores.pinecone.PineconeStore` | `pip install "memory-correctness[pinecone]"` | Experimental adapter |
| pgvector | `memory_correctness.stores.pgvector.PgvectorStore` | `pip install "memory-correctness[pgvector]"` | Experimental adapter |
| Custom | Extend `MemoryStore` base class | `pip install memory-correctness` | Stable interface |
| DictStore | `memory_correctness.stores.dict_store.DictStore` | Built-in (testing) | Test/demo store |

## License

MIT
