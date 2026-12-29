# OpenAlex RAG Experiments

Compare two ways of retrieving OpenAlex research works:

- **Hybrid RAG:** dense vector search and BM25, combined with Reciprocal Rank
  Fusion (RRF).
- **One-hop GraphRAG:** Neo4j full-text search followed by expansion through
  citation, author, and topic relationships.

Both modes use the same local OpenAlex snapshot and can send their retrieved
results to the same Ollama answer generator. The API does not search OpenAlex
live.

## How it fits together

```mermaid
flowchart LR
    openalex["OpenAlex"] --> snapshot["Local JSONL snapshot"]
    snapshot --> index["Build indexes"]
    index --> qdrant["Qdrant vectors"]
    index --> bm25["BM25 index"]
    index --> neo4j["Neo4j graph"]
    user["Question"] --> api["FastAPI and UI"]
    qdrant --> api
    bm25 --> api
    neo4j --> api
    api --> ollama["Optional Ollama answer"]
```

Download and indexing are separate operations. Ingestion prepares each work
once, then writes text chunks to Qdrant and BM25 and work relationships to
Neo4j. Start the API only after building the indexes you want to use.

## Quickstart

### 1. Install Python dependencies

Python 3.9 or later is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Start Qdrant and Neo4j

Start Docker Desktop first on macOS, then run:

```bash
docker compose -f docker/docker-compose.yml up -d qdrant neo4j
```

The default local Neo4j credentials are `neo4j` / `openalex-local-only`.
Configure matching settings in `.env` if you change them.

### 3. Download OpenAlex works

```bash
python scripts/download_openalex_sample.py \
  --output data/raw/openalex_rag_works.jsonl
```

By default, the script searches for `"retrieval-augmented generation"` and
downloads up to 10,000 works with abstracts. Use `--limit 5000` for a smaller
snapshot. Downloads can resume from the script's `.partial` files after an
interruption. For higher OpenAlex API limits, set `OPENALEX_API_KEY` and
`OPENALEX_MAILTO`.

### 4. Build the indexes

```bash
python -m src.ingestion.pipeline \
  --input-jsonl data/raw/openalex_rag_works.jsonl
```

This builds the dense and BM25 indexes and loads the Neo4j graph. To skip a
backend, use `--skip-vector` or `--skip-graph`. Use `--max-works 5000` to ingest
only part of the snapshot.

### 5. Start the API and UI

Answer generation is optional. To use it, install Ollama, download a model,
and set `OLLAMA_BASE_URL` and `OLLAMA_MODEL` in `.env`:

```bash
ollama pull qwen2.5:3b
ollama serve
```

In another terminal, with the virtual environment active:

```bash
uvicorn src.main:app --reload
```

Open [http://localhost:8000](http://localhost:8000). Choose **Hybrid RAG** or
**One-hop GraphRAG**, enter a question, and select how many results to retrieve.
The UI defaults to five; answer generation can be turned off.

### Example questions

Try questions about works in the downloaded snapshot, such as:

- Which work systematically compares RAG with GraphRAG?
- Which work introduces GraphRAG for query-focused summarization?
- Which work benchmarks RAG on multi-hop queries?
- Which work introduces the Comprehensive RAG Benchmark?
- Which study compares Graph RAG and Vector RAG for semistructured JSON data?

The app searches only the local snapshot, not all of OpenAlex. These examples
are most likely to work with the default download, which searches for
retrieval-augmented generation. If you download a different sample, ask about
topics covered by that sample. Turn on **Generate cited answer** to have Ollama
write an answer from the retrieved works; otherwise, the UI shows the retrieved
results without a generated summary.

## Evaluate retrieval

The starter dataset, `data/openalex_rag_eval_dataset.json`, contains ten draft
queries and relevant work IDs. Review the labels against the source works
before interpreting the scores.

```bash
python -m src.evaluation.runner \
  --dataset data/openalex_rag_eval_dataset.json \
  --top-k 5 \
  --output results/latest_results.json
```

The runner compares **Hybrid** and **One-hop GraphRAG** using Recall@K, MRR@K,
nDCG@K, and retrieval latency. This evaluation is retrieval-only: it does not
call the answer-generating LLM or estimate generation costs. Dense retrieval
still runs the local embedding model to encode each query. Results are saved
to `results/`.

### Preview results

Show a compact summary of metrics and latency for each retrieval mode:

```bash
jq '.systems | map_values({metrics, latency_ms})' results/latest_results.json
```

Inspect per-query rankings and metrics for one mode:

```bash
jq '.systems.hybrid.queries[] | {query, relevant_chunk_ids, ranked_chunk_ids, metrics}' \
  results/latest_results.json
```

Replace `hybrid` with `one_hop` to inspect graph retrieval. You can also open
`results/latest_results.json` in VS Code and choose **Format Document** to
pretty-print the full report.

## Project layout

- `scripts/`: download bounded OpenAlex snapshots.
- `src/ingestion/` and `src/processing/`: prepare works and build indexes.
- `src/indexing/`: write dense vectors and BM25 data.
- `src/retrieval/`: dense, sparse, hybrid, and one-hop graph retrieval.
- `src/inference/`: shared answer generation and Ollama integration.
- `src/evaluation/`: dataset validation, metrics, and experiment runner.
- `src/ui/`: browser interface served by FastAPI.

## Stop services

Stop Uvicorn with `Ctrl+C` in the terminal where it is running. If it was
started in the background, find the process listening on port 8000:

```bash
lsof -nP -iTCP:8000 -sTCP:LISTEN
```

Then stop that specific process using its PID from the `lsof` output:

```bash
kill <PID>
```

Stop Docker services with:

```bash
docker compose -f docker/docker-compose.yml down
```

Stop Ollama with `Ctrl+C` in its terminal.
