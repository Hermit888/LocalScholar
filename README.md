# Overview
LocalScholar is a fully locally deployed academic paper retrieval and question-answering system; it handles the entire process from retrieval to generation without relying on any external large model APIs.

# File Structure
```
LocalScholar/
├── db/                                         # PostgreSQL schema
│   ├── schema.sql                              # CREATE TABLE / indexes (safe to re-run)
│   └── init_db.py                              # Apply schema.sql from Python
│
├── ingestion/                                  # Offline: fetch papers and build the index
│   ├── arxiv_client.py                         # Pull metadata from the arXiv API
│   ├── ss_enricher.py                          # Add citation count and venue from Semantic Scholar
│   ├── ingestor.py                             # Write arXiv metadata into PostgreSQL
│   └── embedder.py                             # Encode title+abstract (SPECTER2 proximity) into Qdrant
│
├── discovery/                                  # Online: turn a natural-language query into a paper list
│   ├── query2json.py                           # Qwen3.5-2B: query → topics, category, dates, num_results
│   ├── retriever.py                            # BM25 + SPECTER2 adhoc_query + RRF (top 50)
│   ├── reranker.py                             # Cross-encoder second-stage ranking
│   ├── summary_retrieval.py                    # Per-paper 2–3 sentence summary and display card
│   └── discovery.py                            # Orchestrates the four steps above
│
├── question_answer/                            # QA layer (not implemented yet)
│
├── test/                                       # Smoke tests, one file per module
│
├── data/                                       # Local Qdrant storage (gitignored)
├── .env                                        # Postgres, Ollama, Qdrant, model ids (gitignored)
├── requirements.txt
└── README.md
```

# Pipeline

Two stages. Ingestion runs offline and fills the stores. Discovery runs on each user query and only reads those stores.

## 1. Ingestion (offline)

```
arXiv API
    │  title, abstract, authors, dates, category, doi, pdf url
    ▼
ingestion/arxiv_client.py
    │
    ▼
ingestion/ingestor.py  ──────────►  PostgreSQL  (papers table)
                                        │
                    ┌───────────────────┴────────────────────┐
                    ▼                                        ▼
        ingestion/ss_enricher.py                 ingestion/embedder.py
        Semantic Scholar                          SPECTER2 proximity adapter
        citation_count, venue                     title [SEP] abstract → 768-d
                    │                                        │
                    ▼                                        ▼
              PostgreSQL                              Qdrant
              (same papers row)                       collection: papers_abstract
```

`embedder.py` and `retriever.py` share the same UUID5 point id derived from `arxiv_id`, so a paper in PostgreSQL and its vector in Qdrant always refer to the same row.

## 2. Discovery (online)

```
User query  (Chinese or English)
    │
    ▼
discovery/query2json.py          Ollama / Qwen3.5-2B, non-thinking
    │  topics, category | null, date_from, date_to, num_results
    ▼
discovery/retriever.py
    │
    ├─ PostgreSQL WHERE          category and/or date (null = no filter)
    │       │
    │       ├─ BM25              title + abstract vs joined topics
    │       └─ Qdrant            SPECTER2 adhoc_query, restricted to those paper ids
    │
    └─ RRF                       score = Σ 1 / (60 + rank)  →  top 50
            │
            ▼
discovery/reranker.py            cross-encoder/ms-marco-MiniLM-L-6-v2
    │  query = joined topics (English keywords, not the raw user text)
    │  document = title + abstract
    │  → top num_results (default 5)
    ▼
discovery/summary_retrieval.py   Qwen3.5-2B, non-thinking
    │  2–3 sentence summary, publication status, display card
    ▼
Paper list returned to the caller
```

Entry point:

```powershell
python -c "import asyncio; from discovery.discovery import discover; asyncio.run(discover('knowledge graph embedding 2020'))"
```

Or run the full smoke test:

```powershell
python test/test_discovery_full_pipeline.py
```

The QA layer (`question_answer/`) is separate. Discovery stops at a ranked, summarized paper list. Reading a chosen PDF and answering a question about it is the next stage.

# Implementation (Store Data to PostgreSQL and Qdrant)
1. Install [PostgreSQL](https://www.postgresql.org/download/) and [Docker Desktop](https://www.docker.com/products/docker-desktop/)
2. Copy and paste ./db/schema.sql into PostgreSQL or run ./db/init_db.py to create table.
3. Run ./ingestion/ingestor.py to fetch and store paper information from arXiv. Option: run ./ingestion/ss_enricher.py to crawl and store each paper's citation count.
4. Store paper vectors in Qdrant. See [Vector database (Qdrant)](#vector-database-qdrant) below.

# Vector database (Qdrant)

Qdrant runs locally in Docker. No Qdrant Cloud account is required. Paper vectors are written by `ingestion/embedder.py`, which reads title and abstract from PostgreSQL, encodes them with SPECTER2 (`proximity` adapter), and upserts them into the `papers_abstract` collection.

- Vector size: 768 (fixed by SPECTER2)
- Distance: cosine
- Point id: deterministic UUID from `arxiv_id` (safe to re-run)
- Payload: `arxiv_id`, `title`, `submitted_date`, `primary_category`, `citation_count`, `venue`

Connection settings live in `.env`:

```
QDRANT_HOST=localhost
QDRANT_PORT=6333
```

## 1. Start Docker Desktop

Open Docker Desktop from the Start menu and wait until it is fully running (the whale icon in the taskbar stops animating). The Docker CLI cannot create containers until the Desktop daemon is up.

## 2. Create and start the Qdrant container

From the project root in PowerShell:

```powershell
docker run -d --name qdrant-localscholar -p 6333:6333 -p 6334:6334 -v "${PWD}/data/qdrant_storage:/qdrant/storage" qdrant/qdrant
```

This pulls the `qdrant/qdrant` image on first use, listens on port 6333, and stores data in `data/qdrant_storage` so vectors survive a container restart.

If the container already exists, start it instead of creating it again:

```powershell
docker start qdrant-localscholar
```

## 3. Install embedding dependencies

```powershell
pip install -r requirements.txt
```

`embedder.py` needs `qdrant-client`, `torch`, `transformers`, and `adapters`.

## 4. Encode papers and write them to Qdrant

PostgreSQL must already contain papers (`ingestion/ingestor.py`, and optionally `ingestion/ss_enricher.py`). Then:

```powershell
python ingestion/embedder.py
```

The first run downloads SPECTER2 (`allenai/specter2_base` plus the proximity adapter, about 440 MB) into the Hugging Face cache at `C:\Users\<you>\.cache\huggingface\hub\`. Later runs use that cache.

## 5. Inspect the vectors

Open [http://localhost:6333/dashboard](http://localhost:6333/dashboard).

- Collection `papers_abstract` is the vector table.
- The Points tab lists each paper's id and payload (title, date, category, citation count, venue).
- Graph shows the selected paper (yellow) and its nearest neighbors (green). `limit` is how many neighbors to return.
- Find similar runs a cosine search from that paper's vector and returns the closest papers. 
