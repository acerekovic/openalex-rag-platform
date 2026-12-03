# OpenAlex RAG Platform: Implementation Status

## Current MVP

| Area | Status | Evidence |
|---|---|---|
| OpenAlex ingestion | Implemented | Bounded PyAlex Works pagination, raw JSONL sample snapshots, metadata normalization, abstract reconstruction, and shared chunk creation |
| Traditional hybrid retrieval | Implemented | Sentence Transformers/Qdrant dense retrieval fused with BM25 using reciprocal-rank fusion |
| One-hop GraphRAG | Implemented | Neo4j Work/Author/Topic nodes, citation/authorship/topic edges, full-text seed search, and one-hop expansion |
| Retrieval evaluation | Implemented | Same-dataset hybrid/one-hop comparison with Recall@K, MRR@K, nDCG@K, and per-query latency |
| Answer evaluation | Implemented (screening) | Same Ollama generator for all modes; labeled-term match; human review remains necessary |
| Inference cost tracking | Implemented (estimate) | Approximate answer-generation token counts and configurable USD-per-million-token rates |
| Technical report | Protocol ready | No performance findings are claimed until a real corpus and reviewed judgments are evaluated |

## Follow-up milestones

1. Ensure the vector and Neo4j indexes use the same snapshot, then
   run and record the two-mode retrieval benchmark.
2. Review the query judgments and add a human-reviewed answer correctness
   rubric before making comparative quality claims.
3. Record corpus and configuration details, latency distributions, and
   confidence intervals in the technical report.

OpenAlex update polling, deletion reconciliation, and full synchronization are
out of scope; experiments use explicit local snapshots.
