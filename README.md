# Welspun One RAG API

This FastAPI service retrieves evidence about the seven Welspun One parks from the prepared topic-based TXT files. It uses BGE-Large embeddings, PostgreSQL with pgvector cosine search, and optional BGE reranking. Excerpts include the original PDF page or PowerPoint slide, and comparisons retrieve evidence separately for each park.

## Run locally on Windows

Use Python 3.11 and Docker with Compose, or point `DATABASE_URL` at an existing PostgreSQL database with pgvector available. Run these commands from the project folder.

```cmd
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
if not exist .env copy .env.example .env
```

Set `POSTGRES_PASSWORD` and `RAG_API_KEY` in your private `.env`. Generate an API key with `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Compose and FastAPI use the same PostgreSQL settings from `.env`. Set `DATABASE_URL` when your database needs a custom connection URL.

```cmd
docker compose -p welspun-rag-local up -d --wait db
.venv\Scripts\python.exe -m app.ingest
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Skip the Compose command when using an existing database. The ingestion account needs permission to create the tables and enable the `vector` extension if it has yet to be enabled. The embedding and reranking models download from Hugging Face on first use, and CPU inference can take time. The database and API bind to localhost by default. For callers on other hosts, place the API behind your internal HTTPS endpoint and keep the API key in the calling application's backend.

Open [Swagger UI](http://127.0.0.1:8000/docs), select **Authorize**, and enter your `RAG_API_KEY`. Check indexing status at [health](http://127.0.0.1:8000/health).

Set `RERANKER_ENABLED=false` for a local smoke test with BGE embeddings and pgvector alone. This skips the reranker download and returns passages in vector similarity order. Reranking is enabled by default.

Model identifiers and the embedding query prefix come from `.env`. The index uses 1,024-dimensional vectors. If you change `EMBEDDING_MODEL`, rebuild the index with `python -m app.ingest --force` before serving queries on it.

## Call it from another application

| Route | Purpose |
| --- | --- |
| `POST /v1/retrieve` | Get ranked passages and source metadata for your agent. |
| `GET /v1/projects` | List the indexed project IDs. |
| `GET /health` | Check database connectivity and index readiness. |
| `GET /openapi.json` | Read the OpenAPI contract or generate a client. |

Send `X-API-Key` with every `/v1/` request. The Welspun One agent in `D:\welspunONE_Project` uses `RAG_API_URL` and `RAG_API_KEY` in its private `.env`. Point `RAG_API_URL` to the full retrieval URL, such as `http://127.0.0.1:8000/v1/retrieve`. The agent's `rag_search` tool passes the excerpts to its own model for answering and keeps conversation history in the agent database.

```python
import os

import httpx

with httpx.Client(
    headers={"X-API-Key": os.environ["RAG_API_KEY"]},
    timeout=180.0,
) as rag:
    response = rag.post(os.environ["RAG_API_URL"], json={
        "question": "What is the clear height of Talegaon Block A1?",
        "projects": ["talegaon"],
    })
    response.raise_for_status()
    result = response.json()
    for passage in result["evidence"]:
        print(passage["filename"], passage["locator_type"], passage["pages"], passage["content"])
```

Successful retrievals are saved in `rag_query_logs` with the question, selected chunks, scores, and processing time. Match a response's `X-Request-ID` to `query_id` in PostgreSQL. Historical rows and their session and answer fields remain available for reporting.

`projects` is optional and accepts project IDs such as `hailey-mandi` or `bilaspur-tauru`. Specify a list to compare named parks. `top_k` optionally controls how many passages to use, per project for a comparison. The default is five for a single search and two per project for a comparison. Comparisons depend on the available evidence and its measurement definitions. The service treats leasing and handover figures as document snapshots.

## Refresh the index

The ingestion CLI reads `RAG_documents/txt_files_for_semantic_chunking/`. It groups passages by document and topic, uses the BGE tokenizer to enforce a maximum of 450 tokens per chunk, and retains the page or slide numbers and `chunk_index`. It refreshes changed TXT files in one transaction. Run `python -m app.ingest --force` to rebuild all supplied files. Removing a TXT file from the folder leaves its existing index entry in PostgreSQL until an administrator removes the document record.
