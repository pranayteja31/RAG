import json
import logging
import os
import secrets
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.search import RAGSearch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")

DATA_DIR = Path("data")
ALLOWED = {".pdf", ".txt", ".csv", ".xlsx", ".docx", ".json"}
MAX_BYTES = 10 * 1024 * 1024
RATE_PER_MINUTE = 10
hits = defaultdict(deque)


@asynccontextmanager
async def lifespan(app):
    app.state.rag = RAGSearch()
    yield


app = FastAPI(lifespan=lifespan)


def rate_limit(request: Request):
    # shortcut: in memory, so per process; use Redis if you run more than one
    now, seen = time.monotonic(), hits[request.client.host]
    while seen and now - seen[0] > 60:
        seen.popleft()
    if len(seen) >= RATE_PER_MINUTE:
        raise HTTPException(429, "Too many requests, wait a minute")
    seen.append(now)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    history: list[Message] = Field(default_factory=list, max_length=10)


@app.post("/query", dependencies=[Depends(rate_limit)])
def query(body: Query, request: Request):
    def lines():
        try:
            history = [m.model_dump() for m in body.history]
            for event in request.app.state.rag.stream(body.question, history):
                yield json.dumps(event) + "\n"
        except Exception:
            log.exception("query failed")
            yield json.dumps({"type": "error", "text": "The request failed. Try again."}) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.post("/ingest", dependencies=[Depends(rate_limit)])
def ingest(file: UploadFile, request: Request, x_api_key: str = Header("")):
    key = os.getenv("INGEST_KEY")
    if not key or not secrets.compare_digest(x_api_key.encode(), key.encode()):
        raise HTTPException(401, "Wrong or missing upload key")

    name = Path((file.filename or "").replace("\\", "/")).name  # drop any folders
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(400, "Unsupported file type")
    content = file.file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "File is larger than 10 MB")

    folder = DATA_DIR / "uploads"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (Path(name).stem + suffix)
    if path.exists():
        raise HTTPException(409, "A file with this name already exists")
    path.write_bytes(content)

    rag = request.app.state.rag
    try:
        rag.reindex(str(DATA_DIR))
    except Exception:
        path.unlink(missing_ok=True)
        log.exception("indexing failed")
        raise HTTPException(500, "Indexing failed")
    if not any(m["source"] == str(path.resolve()) for m in rag.vectorstore.metadata):
        path.unlink()
        raise HTTPException(400, "No text could be read from this file")
    return {"indexed": path.name}