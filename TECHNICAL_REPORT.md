# Traditional RAG vs. GraphRAG: OpenAlex Experiment

## Objective

Compare hybrid retrieval (dense vectors fused with BM25) and one-hop graph retrieval over the same OpenAlex works sample and answer-generation model. Measure retrieval quality, answer quality, latency, and estimated inference cost; then identify the query types where graph structure changes the outcome.

## Experimental protocol

- **Dataset:** Bounded raw OpenAlex Works JSONL sample under `data/raw/`,
  prepared once and shared across retrieval indexes.
- **Traditional RAG system:** Sentence-Transformers embeddings in Qdrant fused
  with BM25 retrieval using Reciprocal Rank Fusion.
- **One-hop graph system:** Neo4j full-text seed retrieval followed by citation,
  co-author, and shared-topic expansion.
- **Generator:** Same model served by a separately running local Ollama server
  for all systems when answer evaluation is enabled. No hosted LLM provider
  is currently integrated.
- **Retrieval metrics:** Recall@1/3/5/10, MRR@1/3/5/10, nDCG@1/3/5/10,
  mean/p95 retrieval latency.
- **Answer check:** Manually authored expected terms as an initial screening
  metric; conclusions require human review of blinded answers.
- **Cost:** Character-count token estimates multiplied by configured rates.
  Local inference has no direct API-token charge in this estimate; hardware
  and electricity are excluded. Evaluation estimates cover per-query answer
  generation.
- **Ingestion:** Explicit CLI/batch operations build Qdrant, BM25, and Neo4j
  indexes from a local JSONL snapshot. Snapshot download is separate. The HTTP API
  serves the UI at `/` and queries prebuilt indexes; it does not ingest data.

Run instructions and the expected evaluation JSON shape are in
[README.md](README.md). Do not report scores until the dataset and relevance
labels have been reviewed.

## Results

**Status: Pending a fresh two-mode run and human-reviewed evaluation queries.**

| System | Recall@5 | MRR@5 | nDCG@5 | Mean retrieval ms | Answer correctness | Estimated inference USD |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid RAG | — | — | — | — | — | — |
| One-hop GraphRAG | — | — | — | — | — | — |

## Interpretation

Complete this section after multiple runs. Discuss query categories, examples
where graph relations changed rankings, answer citation support, variance,
and any quality/latency/cost trade-offs. Do not infer GraphRAG value from a
single aggregate score or from retrieval metrics alone.
