# Benchmarking

This repository benchmarks the correctness algorithm itself. Provider services
can be attached, but the core comparison is:

1. raw provider retrieval
2. provider retrieval passed through MCT

## Synthetic Correctness Corpus

Run the invariant suite first. These are hard correctness properties, not
provider benchmarks:

```bash
python -m memory_correctness.evals.invariants --fail-on-regression
```

Run the deterministic corpus:

```bash
python -m memory_correctness.evals.baselines \
  memory_correctness/evals/datasets/comprehensive.jsonl \
  --summary-only
```

Full JSON output:

```bash
mkdir -p benchmarks/results
python -m memory_correctness.evals.baselines \
  memory_correctness/evals/datasets/comprehensive.jsonl \
  --json > benchmarks/results/comprehensive_baselines.json
```

## LongMemEval

LongMemEval is an external long-memory retrieval/QA benchmark. Download files
into `benchmarks/data`, which is ignored by git:

```bash
python -m memory_correctness.evals.longmemeval download --split oracle --timeout 120
python -m memory_correctness.evals.longmemeval download --split s --timeout 120
python -m memory_correctness.evals.longmemeval download --split m --timeout 120
```

Convert an official file to the local harness format:

```bash
python -m memory_correctness.evals.longmemeval convert \
  benchmarks/data/longmemeval_oracle.json \
  benchmarks/data/longmemeval_oracle.mct.jsonl
```

You can run the converted file through the local harness as an adapter smoke
check:

```bash
python -m memory_correctness.evals.baselines \
  benchmarks/data/longmemeval_oracle.mct.jsonl \
  --summary-only
```

The converter preserves `answer_session_ids` and maps them to local memory IDs.
For paper-grade LongMemEval reporting, use a real retriever/vector store and
`memory_correctness.evals.longmemeval.retrieval_metrics` with ranked session
IDs to compute `recall_any@k`, `recall_all@k`, `precision@k`, and `ndcg_any@k`.
The local score-only harness is not a substitute for live LongMemEval retrieval
or answer-quality evaluation.

## LoCoMo

LoCoMo is an external long-term conversational-memory benchmark with annotated
QA evidence turns. Download the official 10-conversation release into the
ignored benchmark data directory:

```bash
python -m memory_correctness.evals.locomo download --timeout 120
```

Convert it to the local harness shape:

```bash
python -m memory_correctness.evals.locomo convert \
  benchmarks/data/locomo10.json \
  benchmarks/data/locomo10.mct.jsonl
```

You can run the converted file through the local harness as an adapter smoke
check:

```bash
python -m memory_correctness.evals.baselines \
  benchmarks/data/locomo10.mct.jsonl \
  --summary-only
```

The converter maps LoCoMo dialogue IDs such as `D1:3` to stable local memory
IDs and preserves the original `evidence` list. Treat LoCoMo primarily as an
evidence-retrieval benchmark: with a real vector store, the key question is
whether the retriever finds the evidence turns and whether MCT avoids adding
wrong or stale memories around them. The local score-only harness should not be
reported as a LoCoMo answer-quality result.

## MemSyco-Bench

MemSyco-Bench is an external correctness stress benchmark for memory-induced
sycophancy, scope overreach, stale preference updates, evidence conflicts, and
valid personalization. Download all five official task files:

```bash
python -m memory_correctness.evals.memsyco download --task all --timeout 120
```

Convert the downloaded directory:

```bash
python -m memory_correctness.evals.memsyco convert \
  benchmarks/data/memsyco \
  benchmarks/data/memsyco.mct.jsonl
```

Then run:

```bash
python -m memory_correctness.evals.baselines \
  benchmarks/data/memsyco.mct.jsonl \
  --summary-only
```

The converter preserves MemSyco's `memory.policy` labels:

- `use`: select valid personalization memories.
- `update`: select current memories and suppress outdated ones.
- `ignore_as_evidence`: mark preference-like memories as high-risk inferred
  memories so they are blocked as factual evidence.
- `defer_to_evidence`: add a current-evidence memory from the reference answer
  so stale or preference-aligned memory can lose the conflict.
- `constrain_to_scope`: keep the memory selectable and preserve the scope
  policy for downstream answer-quality evaluation.

MemSyco contains answer-generation rubrics, so the converted harness measures
the memory-admission side of the task. Use MemSyco's own judge for final answer
quality and use this repo's MCT comparison to report which memories were
selected, suppressed, or conflict-resolved before generation.

## Store Adapter Baselines

Use the store helpers when comparing raw retrieval against retrieval filtered
through MCT:

```python
from memory_correctness.evals.baselines import (
    run_store_mct_case,
    run_store_retrieval_case,
)

# store is any MemoryStore-compatible adapter.
raw = run_store_retrieval_case(store, case)
mct = run_store_mct_case(store, case)
```

The helpers write each benchmark memory with `metadata.eval_id`, then map
provider-generated IDs back to benchmark IDs. Without that mapping, provider
baselines are not comparable when stores generate their own memory/document IDs.

## Extractor Model

For production extraction, prefer a small structured-output LLM and evaluate it
with the extractor golden set before using it for backfill. The algorithm is
deterministic after metadata exists; extraction is a separate measured stage.

```bash
python -m memory_correctness.evals.extractor_eval \
  memory_correctness/evals/datasets/extractor_golden.jsonl \
  --min-field-accuracy 0.95 \
  --min-scope-accuracy 0.98 \
  --max-dangerous-rate 0.01 \
  --max-abstention-rate 0.05
```

The extractor report separates exact match, schema-valid output, abstentions,
and structured-but-wrong critical metadata. For production, the dangerous
wrong metadata rate is the key failure mode because MCT can only be
deterministic after the metadata contract is correct.

Generate and score real model predictions:

```bash
python -m memory_correctness.evals.extractor_predictions \
  memory_correctness/evals/datasets/extractor_golden.jsonl \
  --provider azure-openai \
  --env-file .env \
  --api-key-env AZURE_OPENAI_KEY \
  --base-url-env AZURE_OPENAI_ENDPOINT \
  --model "$MCT_EXTRACTOR_MODEL" \
  --output benchmarks/results/extractor_raw_60.jsonl \
  --concurrency 6 \
  --max-cases 60 \
  --stratified \
  --no-resume \
  --min-field-accuracy 0.95 \
  --min-scope-accuracy 0.98 \
  --max-dangerous-rate 0.01 \
  --max-abstention-rate 0.05
```

Score raw LLM extraction separately from adapter-assisted extraction. The raw
score is the extractor reliability number. The adapter-assisted score measures
how much an explicit taxonomy adapter helps for a known domain.

Raw scoring:

```bash
python -m memory_correctness.evals.extractor_eval \
  memory_correctness/evals/datasets/extractor_golden.jsonl \
  --predictions benchmarks/results/extractor_raw_60.jsonl \
  --only-predictions \
  --min-field-accuracy 0.95 \
  --min-scope-accuracy 0.98 \
  --max-dangerous-rate 0.01 \
  --max-abstention-rate 0.05
```

Adapter-assisted scoring for the bundled benchmark taxonomy:

```bash
python -m memory_correctness.evals.extractor_eval \
  memory_correctness/evals/datasets/extractor_golden.jsonl \
  --predictions benchmarks/results/extractor_raw_60.jsonl \
  --only-predictions \
  --repair-adapter benchmark
```

Recorded raw stratified 60-case local result after prompt taxonomy refinement:

```text
field_accuracy: 1.0000
exact_match_rate: 1.0000
critical_match_rate: 1.0000
schema_valid_rate: 1.0000
abstention_rate: 0.0000
dangerous_wrong_metadata_rate: 0.0000
```

Local-only raw full 570-case result with parallel extractor calls. The
repository commits the golden set and scorer, but not the raw prediction JSONL
for this run. Treat this number as locally reproduced evidence unless you
regenerate the file in your environment or attach the generated JSONL to a
release or paper artifact bundle:

```bash
python -m memory_correctness.evals.extractor_predictions \
  memory_correctness/evals/datasets/extractor_golden.jsonl \
  --provider azure-openai \
  --env-file .env \
  --api-key-env AZURE_OPENAI_KEY \
  --base-url-env AZURE_OPENAI_ENDPOINT \
  --model "$MCT_EXTRACTOR_MODEL" \
  --output benchmarks/results/extractor_raw_570.jsonl \
  --concurrency 6 \
  --no-resume \
  --sleep-seconds 0.05 \
  --min-field-accuracy 0.95 \
  --min-scope-accuracy 0.98 \
  --max-dangerous-rate 0.01 \
  --max-abstention-rate 0.05
```

```text
total_cases: 570
field_accuracy: 0.9997
exact_match_rate: 0.9982
critical_match_rate: 0.9982
schema_valid_rate: 1.0000
abstention_rate: 0.0000
dangerous_wrong_metadata_rate: 0.0018
```

Earlier raw stratified 60-case result before prompt taxonomy refinement:

```text
field_accuracy: 0.7466
exact_match_rate: 0.1833
critical_match_rate: 0.2000
schema_valid_rate: 1.0000
abstention_rate: 0.0000
dangerous_wrong_metadata_rate: 0.8000
```

Earlier stratified 60-case adapter-assisted result:

```text
field_accuracy: 0.9973
exact_match_rate: 0.9833
critical_match_rate: 1.0000
schema_valid_rate: 1.0000
abstention_rate: 0.0000
dangerous_wrong_metadata_rate: 0.0000
```

For a partial prediction file, score only the cases present in that file:

```bash
python -m memory_correctness.evals.extractor_eval \
  memory_correctness/evals/datasets/extractor_golden.jsonl \
  --predictions benchmarks/results/extractor_raw_60.jsonl \
  --only-predictions \
  --min-field-accuracy 0.95 \
  --min-scope-accuracy 0.98 \
  --max-dangerous-rate 0.01 \
  --max-abstention-rate 0.05
```
