# OpenAlex RAG Architecture Experiments

An experimental platform for comparing hybrid vector retrieval and one‑hop knowledge‑graph retrieval over [OpenAlex](https://help.openalex.org/) metadata using the same corpus and answer‑generation infrastructure.



## What is implemented

- A standalone PyAlex downloader for bounded OpenAlex Works searches and
  processing that prepares work metadata and chunks searchable text from local
  JSONL snapshots.
- The same prepared OpenAlex records feed vector/BM25 indexes and the Neo4j
  metadata graph.
- Traditional hybrid retrieval combining Sentence Transformers/Qdrant with
  BM25 using reciprocal-rank fusion.
- Neo4j knowledge graph of works, authors, topics, and citation edges.
- One-hop GraphRAG retrieval using a Neo4j full-text seed search followed by
  author, topic, and citation-neighbor expansion.

- An evaluation command reporting Recall@K, MRR@K, nDCG@K, and retrieval
  latency for all three retrieval modes.
- Optional same-model answer generation with a simple expected-term correctness
  check and explicitly estimated token/cost reporting.

The evaluation does not ship with fabricated OpenAlex relevance judgments.
Create a small, human-reviewed evaluation dataset before interpreting scores.

## Code layout

- `src/ingestion/` loads local OpenAlex snapshots and coordinates indexing.
- `src/processing/` prepares OpenAlex records and chunks their fields into
  plain-text retrieval documents.
- `src/indexing/` writes chunks to the dense and BM25 indexes.
- `src/retrieval/` contains dense, sparse, hybrid, and one-hop retrieval.
- `src/inference/` contains the shared answer-generation service and Ollama
  provider.
- `src/evaluation/` contains dataset validation, retrieval metrics, and
  experiment runners.

## Architecture

The system has three separate flows: Docker provides runtime services and
persistent storage, host-side commands build indexes, and the API uses those
indexes to answer a user's question.

### 1. Docker and storage architecture

```mermaid
flowchart TD
    subgraph host["Your Mac / project directory"]
        ingestion["Python download and index-build commands<br/>run on host"]
        data --> ingestion
    end

    subgraph compose["Docker Compose"]
        api["API container<br/>port 8000"]
        qdrant["Qdrant<br/>port 6333"]
        neo4j["Neo4j<br/>ports 7474 / 7687"]
        qvol[("Named volume<br/>qdrant_data")]
        nvol[("Named volume<br/>neo4j_data")]
        ollama["Optional Ollama container<br/>container-ollama profile"]
        ovol[("Named volume<br/>ollama_data")]
        qdrant --> qvol
        neo4j --> nvol
        ollama --> ovol
        api --> qdrant
        api --> neo4j
    end

    data <-->|"Bind mount: ../data:/app/data"| api
    api -->|"Default: host.docker.internal:11434"| hostOllama["Ollama on host"]
    api -. optional instead .-> ollama
```

Docker Compose runs the API, Qdrant, and Neo4j. Qdrant and Neo4j persist their
databases in Docker named volumes. The API container sees project files
through the `data/` bind mount. Ollama normally runs on the host; a
containerized Ollama is also available through the `container-ollama` profile.
The downloader and index-building commands are separate host-side operations;
starting Docker does not download data or build indexes.

### 2. Data ingestion and index building

Both index-building commands use the same local OpenAlex snapshot, but they
are independent. Download a snapshot first with
`scripts/download_openalex_sample.py`; the remaining steps can be rerun
separately as needed.

```mermaid
flowchart TD
    openalex["OpenAlex API"] --> download["Download works with abstracts"]
    download --> snapshot["JSONL snapshot<br/>data/raw/openalex_rag_works.jsonl"]

    subgraph traditional["Traditional and One-hop build<br/>python -m src.ingestion.pipeline"]
        snapshot --> prepare["Normalize works<br/>and create text chunks"]
        prepare --> vectors["Dense vectors"]
        prepare --> bm25["BM25 index<br/>data/index/bm25.pkl"]
        prepare --> metadata["Works, authors, topics,<br/>citations and relations"]
    end

    vectors --> qdrant[("Qdrant<br/>Docker volume")]
    metadata --> neo4j[("Neo4j<br/>Docker volume")]
```

The pipeline writes vectors to Qdrant, BM25 to a local file, and metadata
relationships to Neo4j.

### 3. User query and retrieval

The user selects one retrieval mode in the UI. Each mode searches its own
index; retrieved context is then passed to the shared Ollama answer generator.

```mermaid
flowchart TD
    user["User asks a question<br/>and selects a retrieval mode"] --> api["FastAPI"]
    api --> mode{"Retrieval mode"}

    mode -->|Hybrid RAG| dense["Dense search"]
    qdrant[("Qdrant")] --> dense
    mode -->|Hybrid RAG| sparse["BM25 search"]
    bm25[("data/index/bm25.pkl")] --> sparse
    dense --> fuse["Reciprocal-rank fusion"]
    sparse --> fuse
    fuse --> hybridEvidence["Passages from matching works"]

    mode -->|One-hop GraphRAG| seed["Find seed works<br/>with Neo4j full-text search"]
    neo4j[("Neo4j")] --> seed
    seed --> expand["Expand author, topic,<br/>and citation relationships"]
    expand --> graphEvidence["Matching works and abstracts"]

    hybridEvidence --> context["Retrieved context"]
    graphEvidence --> context
    context --> ollama["Shared Ollama answer generation"]
    ollama --> answer["Answer with source citations"]
```

For a fair comparison, run the same question with the same result limit in
each mode. Evaluation also calls the retrievers against the built
indexes directly and writes results under `results/`.

## Local setup

1. Copy `.env.example` to `.env`. For local development, the default Neo4j
   password is `openalex-local-only`, matching Docker Compose. The API and
   Neo4j must use the same password; override it in `.env` before first startup
   if desired. The default Ollama settings use a local server at
   `http://localhost:11434` with model `qwen2.5:3b`. OpenAlex API credentials,
   if needed for downloading, are separate shell environment variables and
   are not needed by indexing.
2. Install Python dependencies:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"
   ```

3. Start the storage services:

   ```bash
   docker compose -f docker/docker-compose.yml up -d qdrant neo4j
   ```

   Qdrant is available at `localhost:6333`; Neo4j Browser is at
   `http://localhost:7474` and Bolt is at `localhost:7687`.

4. Download a bounded raw JSONL snapshot:

   ```bash
   python scripts/download_openalex_sample.py \
     --search "RAG" \
     --limit 5000 \
     --output data/raw/openalex_rag_works.jsonl
   ```

   The downloader defaults to searching for `"RAG"` and downloading at most
   5,000 works (50 pages at 100 works per page) that have abstracts.
   OpenAlex's abstract-availability filter is always applied before pagination,
   so the limit counts works with abstracts rather than works later discarded
   during processing. Change `--search` to focus on a narrower topic, or lower
   `--limit` for a smaller test snapshot. The script uses PyAlex page
   pagination, retries transient rate limits with exponential backoff, and
   writes completed pages to a resumable `.partial` file. If a request fails,
   rerun the same command to continue from the last complete page; the final
   snapshot replaces the output only after the download completes. The
   downloader skips duplicate work IDs if API result pages overlap. Set
   `OPENALEX_API_KEY` and `OPENALEX_MAILTO` in your shell for higher API
   budgets and identify-yourself headers.
   Export optional `OPENALEX_API_KEY` and `OPENALEX_MAILTO` variables in your
   shell for PyAlex. Raw snapshots in `data/raw/` are excluded from Git.

5. Ingest the local snapshot into the vector/BM25 indexes and Neo4j graph:

   ```bash
   python -m src.ingestion.pipeline \
     --input-jsonl data/raw/openalex_rag_works.jsonl
   ```

   The pipeline only reads local JSONL snapshots; downloading and indexing are
   separate steps. It processes every record in the file, prepares each work
   once, builds plain-text chunks for dense/BM25 retrieval, and passes the same
   prepared works to Neo4j. For vector-only or graph-only indexing, use the
   corresponding `--skip-*` flag.

Corpus ingestion is an explicit CLI/batch operation. The HTTP API serves
queries from indexes that have already been built; it does not ingest Markdown
or download data.

## Run the local LLM

Answer generation currently uses **Ollama running locally**; the project does
not send prompts to a hosted LLM provider. Install Ollama separately from
[ollama.com](https://ollama.com/download), then download the configured model:

```bash
ollama pull qwen2.5:3b
```

Ollama may start its local server automatically. If it is not already running,
start it in its own terminal:

```bash
ollama serve
```

Keep the Ollama process running while using answer generation. Confirm the
model is available with `ollama list`. The `.env` settings must point to the
server and model you are running:

```dotenv
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:3b
```

If you change either value, restart the API so it picks up the new settings.
Without a configured and running Ollama server, retrieval still works; turn
off **Generate cited answer** in the UI.

## Run the UI

From the project root, start the services and API in separate terminals:

1. Start Qdrant and Neo4j, and make sure the indexes have been built:

   ```bash
   docker compose -f docker/docker-compose.yml up -d qdrant neo4j
   ```

2. If you want generated answers, start Ollama as described above and keep it
   running. This step is optional for retrieval-only use.
3. Activate the virtual environment and start the API:

   ```bash
   source .venv/bin/activate
   uvicorn src.main:app --reload
   ```

4. Open the UI at [http://localhost:8000](http://localhost:8000). To check API
   readiness, open [http://localhost:8000/health](http://localhost:8000/health).

The UI is served by FastAPI; there is no separate frontend development server.
Use the **Retrieval** selector to choose Hybrid RAG or One-hop GraphRAG.
The one-hop mode requires Neo4j to be running and populated from the snapshot.

### Example questions

The assistant answers from the works in the indexed snapshot; it does not
search OpenAlex live or add missing works. Try a focused question such as:

- Which work systematically compares traditional RAG with GraphRAG?
- Which work evaluates GraphRAG on domain-specific reasoning tasks?
- Which work studies knowledge-poisoning attacks against GraphRAG?
- Which work applies GraphRAG to context-aware question answering?
- When can graph retrieval help answer complex questions, and what tradeoff
  does it introduce?

The **Results** control defaults to 5. For hybrid retrieval it limits passages;
for graph modes it limits works. For a question comparing ideas across papers,
try increasing it to 10 or 15. Hybrid results can contain multiple passages
from the same work. The LLM synthesizes retrieved evidence and cites it; it
does not independently retrieve more documents or guarantee that the sample
contains the answer.

Use the **Retrieval** selector to choose the architecture:

- **Traditional hybrid RAG** (default) combines dense vector search with BM25
  and returns matching text passages.
- **One-hop GraphRAG** searches Neo4j for seed works, then expands through
  author, topic, and citation relationships. It returns source abstracts.

All modes use the same local OpenAlex snapshot and Ollama answer generator.
To compare fairly, ask the same question with the same result limit in each
mode.

## Stopping services

To stop Docker containers (Qdrant, Neo4j, and the API if running in Docker):

```bash
docker compose -f docker/docker-compose.yml down
```

To stop only specific containers while keeping others running:

```bash
docker compose -f docker/docker-compose.yml stop qdrant    # stop Qdrant only
docker compose -f docker/docker-compose.yml stop neo4j     # stop Neo4j only
docker compose -f docker/docker-compose.yml stop api       # stop the API container only
```

To stop Ollama (if running in a terminal), press `Ctrl+C` in its terminal, or
if it was started as a macOS app, quit it from the menu bar.

If the API was started directly with `uvicorn` (not Docker) and you get
`[Errno 48] Address already in use` when restarting, find and kill the
existing process:

```bash
lsof -i :8000          # find the PID using port 8000
kill <PID>             # replace <PID> with the number from the output
```

Or start the API on a different port:

```bash
uvicorn src.main:app --reload --port 8001
```

## Evaluate retrieval

Start with `data/openalex_rag_eval_dataset.json`. It contains ten candidate
queries and relevant work IDs verified against
`data/raw/openalex_rag_works.jsonl`.
These are draft judgments based on the works' metadata, not human-validated
labels. Review each match against the work record and add or remove IDs before
treating evaluation scores as meaningful. After downloading or changing the
snapshot, rebuild the vector/Neo4j indexes before
evaluation so all modes use the same corpus. Use this JSON shape for additional
judgments:

```json
[
  {
    "query": "Which papers study graph neural networks for molecules?",
    "relevant_work_ids": ["W1234567890"]
  }
]
```

Work IDs must be OpenAlex IDs such as `W1234567890` (or their full OpenAlex
URLs). Run the comparison:

```bash
python -m src.evaluation.runner \
  --dataset data/openalex_rag_eval_dataset.json \
  --top-k 5 \
  --output results/latest_results.json
```

The runner compares Hybrid and One-hop GraphRAG. It measures each retrieval
call independently and reports per-query latency as well as per-system ranking
metrics and mean/p95 latency. Inspect each system's `queries` array in the
output JSON to compare the same question across retrieval modes. Run the same
dataset and top-k against the same corpus and embedding/model configuration
for a fair comparison.

### Optional answer quality and cost experiment

The starter dataset includes draft `expected_answer_terms` for every row, so
you can run the answer experiment as-is. Review and adjust these terms against
the source works before interpreting correctness. Install/run Ollama and
configure `OLLAMA_BASE_URL` and `OLLAMA_MODEL`, then run:

```bash
python -m src.evaluation.runner \
  --dataset data/openalex_rag_eval_dataset.json \
  --generate-answers \
  --output results/latest_results.json
```

This sends all three systems' retrieved context to the same answer generator.
The reported correctness is a transparent substring check against the
human-authored `expected_answer_terms`; it is a screening metric, not a
substitute for expert judging. Token counts are rough character-count
estimates. Set `LLM_INPUT_USD_PER_1M_TOKENS` and
`LLM_OUTPUT_USD_PER_1M_TOKENS` for hosted API price assumptions. With local
Ollama the default direct API cost is zero; electricity and hardware costs are
not modeled. These evaluation estimates cover per-query answer generation.
Generation latency is reported separately from retrieval latency.
If answer generation fails validation for a query (for example, it omits a
required citation), the report records the failed answer and error, marks it
incorrect, and continues the rest of the evaluation; failed generations include
only estimated input cost because output usage is unavailable.

## Experimental questions

1. Does graph expansion improve Recall@K, MRR@K, or nDCG@K?
2. Does that retrieval difference lead to more correct, supportable answers?
3. What are the retrieval and generation latency/cost trade-offs?
4. On which query types does each retrieval architecture add measurable value?

## Limitations and next steps

- OpenAlex records do not provide the full-text corpus required for full-text GraphRAG.
- Evaluation quality depends on curated relevance labels and answer criteria.
  Add multiple query types and enough examples before drawing conclusions.
- The HTTP API is for querying and answer generation; run the ingestion CLI
  separately to build or refresh indexes.

See [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) for the comparison protocol and
the results table to fill after running the experiment.
