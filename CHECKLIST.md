# RAG project: status and roadmap

## Implemented today

| Area | `src/` (the app) | `notebook/pdf_loader.ipynb` only |
|---|---|---|
| Loading | PDF, TXT (CSV/Excel/Word/JSON coded, see bugs) | PDF with PyMuPDF, file metadata |
| Chunking | Recursive character splitter | Same |
| Embeddings | all-MiniLM-L6-v2 | Same, wrapped in a class |
| Vector store | FAISS flat L2, saved to disk | ChromaDB, cosine, deterministic IDs |
| Retrieval | Top-k | Top-k with score threshold |
| Generation | Gemini "summarize this context" | Grounded prompt, sources, history list, summary |

The notebook is ahead of the app. Its "streaming" prints a finished answer in slices, its history is never sent to the model, and its "confidence" is only the top similarity score. Don't claim those three on a resume as they are.

## P0: fix before pushing to GitHub

- [x] Add `.env` to `.gitignore` (it is not ignored now)
- [x] Ignore the generated indexes (`faiss_store/`, `data/vector_store/`); PDFs and text files stay in the repo
- [x] `vectordb.search`: skip `idx == -1` (when `top_k` exceeds the vector count, it returns the last chunk)
- [x] `JSONLoader` has no `jq_schema`, so every JSON file fails
- [x] Excel and Word loaders need `unstructured` and `docx2txt`, which are not listed as dependencies
- [x] `TextLoader` needs `encoding="utf-8"` (Windows default can fail)
- [x] Store `source` and `page` in FAISS metadata (only `text` is kept, so the app cannot cite)
- [x] `app.py` re-embeds everything on every run and loads the embedding model three times
- [x] One dependency list: `requirements.txt` lacks `google-genai`; drop unused groq, openai, langgraph, typesense
- [x] Remove the `src/rag` "Hello" stub or point the script at the real app
- [x] First commit, then small meaningful commits

## P1: what makes it stand out

- [x] **One pipeline.** Move the notebook's good parts into `src/`, pick one vector store
- [x] **Evaluation.** 30-50 question/answer/source triples; measure recall@k, MRR, faithfulness. Do this first, so each item below has a before/after number
- [x] **From-scratch pieces.** Write your own chunker, cosine search and BM25 (the project now leans on LangChain)
- [x] **Hybrid search.** BM25 + dense, merged with reciprocal rank fusion
- [x] **Re-ranking.** Cross-encoder over the top 20
- [x] **Chunking experiments.** Compare sizes and structure-aware splitting; publish the table
- [x] **Grounded answers.** Inline citations, "I don't know" when retrieval is weak
- [x] **Incremental indexing.** Hash files; re-embed only changed ones

## P2: production signals

- [x] FastAPI: `/ingest`, `/query`, real token streaming
- [x] Small UI (Streamlit) with upload and clickable sources
- [x] Conversation memory with follow-up question rewriting
- [x] pytest for chunking, retrieval and empty/bad input; GitHub Actions
- [x] `logging` in place of `print`; record latency and token cost per query
- [x] Retries on LLM errors, file type and size limits on upload, prompt-injection handling for document text
- [x] Dockerfile and a live demo link (with rate limiting)

## P3: package it

- [ ] README: problem, architecture diagram, setup, demo GIF, eval results, design trade-offs
- [ ] Be able to explain: why this chunk size, cosine vs L2, flat vs HNSW, bi-encoder vs cross-encoder
- [ ] Resume bullet with your measured numbers, e.g. "Raised recall@5 from X to Y with hybrid search and re-ranking"

**Skip for now:** agents, GraphRAG, fine-tuning, Kubernetes. A measured, well-explained basic RAG beats a list of buzzwords.
