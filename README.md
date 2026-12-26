# Ask Your Documents: a RAG system

Ask questions about your own PDFs and text files and get answers with page citations.

Retrieval combines dense vector search, a hand-written BM25 and a cross-encoder re-ranker, and is measured on a 46-question evaluation set.

## Features

- **Hybrid retrieval:** FAISS cosine search and BM25, merged with reciprocal rank fusion
- **Re-ranking:** a cross-encoder reorders the top 20 candidates
- **Cited answers:** Gemini answers from the retrieved chunks and cites them by number
- **Follow-up questions:** rewritten into standalone questions using the chat history
- **Streaming:** answers arrive token by token, through the API and the web page
- **Incremental indexing:** only new or changed files are embedded again
- **File types:** PDF, TXT, CSV, XLSX, DOCX, JSON
- **Safeguards:** upload key, type and size limits, rate limiting, retries, prompt-injection instruction

## Results

46 questions, each labelled with the page that answers it.

| Retrieval | recall@5 | MRR |
|---|---|---|
| Dense only | 0.85 | 0.72 |
| Hybrid (dense + BM25) | 0.96 | 0.85 |
| Hybrid + re-ranking | **0.98** | **0.89** |

- **recall@5:** how often the correct page is in the top 5 results
- **MRR:** how high the correct page ranks, on average

The set is small (one question is about 0.02) and was written from the indexed documents, so treat the numbers as a comparison between methods, not as a benchmark. Answer faithfulness is not measured.

Chunk size experiment (hybrid search):

| Size / overlap (characters) | recall@5 | MRR |
|---|---|---|
| 300 / 50 | 0.96 | 0.83 |
| 500 / 100 | 0.93 | 0.80 |
| 800 / 150 | 0.96 | 0.85 |
| 1000 / 200 | 0.96 | 0.81 |
| **1024 / 200 (used)** | 0.96 | 0.85 |

The differences are small, so chunk size matters much less here than adding BM25.

## Architecture

```mermaid
flowchart LR
    subgraph Indexing
        F[Files] --> L[Loaders] --> C[Chunker] --> E[MiniLM embeddings]
        E --> V[(FAISS index)]
        C --> B[(BM25)]
    end
    subgraph Query
        Q[Question + history] --> R[Rewrite follow-up]
        R --> D[Dense top 20]
        R --> K[BM25 top 20]
        D --> M[Rank fusion]
        K --> M
        M --> X[Cross-encoder top 5]
        X --> G[Gemini]
        G --> A[Streamed answer + sources]
    end
    V --> D
    B --> K
```

The Streamlit page calls the FastAPI service over HTTP. In Docker both run in one container and only the page is exposed.

## Project structure

```
api.py              FastAPI: /query (streaming) and /ingest
ui.py               Streamlit chat page
app.py              Command-line example
src/
  data_loader.py    Reads each file type
  chunking.py       Text chunker
  embedding.py      Chunking and embedding pipeline
  vectordb.py       FAISS store, dense and hybrid search
  bm25.py           BM25 and reciprocal rank fusion
  rerank.py         Cross-encoder re-ranking
  indexer.py        Incremental indexing with a file-hash cache
  search.py         Query rewriting, retrieval and answer generation
eval/               Question set and evaluation scripts
tests/              pytest tests
notebook/           Early prototype with ChromaDB
data/               Sample documents; uploads go to data/uploads/ (ignored)
Dockerfile          Container image
```

## Setup

You need Python 3.13, [uv](https://docs.astral.sh/uv/) and a [Gemini API key](https://aistudio.google.com/).

```bash
git clone https://github.com/pranayteja31/RAG.git
cd RAG
uv sync
```

Create a `.env` file:

```
LLM_API=your-gemini-api-key
INGEST_KEY=a-long-random-string
```

`INGEST_KEY` is the password for uploading files. The first run downloads the two models.

## Run

Start the API:

```bash
uv run uvicorn api:app
```

In a second terminal, start the page:

```bash
uv run streamlit run ui.py
```

### With Docker

```bash
docker build -t rag .
docker run --rm -p 7860:7860 --env-file .env rag
```

Open `http://localhost:7860`. Do not put quotes around values in `.env`; Docker keeps them. Files uploaded to a container are lost when it is removed.

## Demo

There is no hosted demo yet. After starting the app, try:

1. "What is BM25?" and open a source to check the citation.
2. "What do its parameters control?" to see follow-up rewriting.
3. Upload a text file with your key, then ask about it.

## API

| Endpoint | Body | Returns |
|---|---|---|
| `POST /query` | `{"question": "...", "history": []}` | One JSON object per line: `sources`, then `token` events, or `error` |
| `POST /ingest` | multipart `file`, header `x-api-key` | `{"indexed": "name"}` |

Interactive docs are at `http://127.0.0.1:8000/docs`.

## Evaluate and test

```bash
uv run python -m eval.run dense      # or: hybrid, rerank
uv run python -m eval.experiment     # chunk size comparison
uv run pytest -q
```

Run the app once first, so the index exists.

## Design choices

| Choice | Reason |
|---|---|
| Hybrid search | Embeddings match meaning; BM25 matches exact terms and names |
| Rank fusion | BM25 and cosine scores are on different scales, so ranks are combined |
| Re-rank 20 only | A cross-encoder is accurate but too slow to run on every chunk |
| Flat FAISS index | Exact search is fast enough for a few hundred chunks |
| Local embedding and re-ranking models | No per-call cost; only answer generation uses an API |

## Limitations

- No score cutoff is set, so "I don't know" depends on the model following its instructions.
- No OCR: scanned pages, figures and most table layouts are lost.
- Chunks do not cross page boundaries.
- The index is rebuilt in memory on changes, and queries wait while it happens.
- Rate limiting is per process. Behind the web page, all visitors share one limit.
- Everyone who uses an instance can search every uploaded file.
- The prompt-injection instruction lowers the risk but does not remove it.
