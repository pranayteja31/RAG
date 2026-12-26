import logging
import hashlib
import pickle
from pathlib import Path

import numpy as np

from src.bm25 import BM25
from src.data_loader import load_all_documents
from src.embedding import EmbeddingPipeline

log = logging.getLogger(__name__)


def sync(store, data_dir="data"):
    """Rebuild the index, embedding only files that are new or changed."""
    pipe = EmbeddingPipeline(model_name=store.embedding_model, chunk_size=store.chunk_size,chunk_overlap=store.chunk_overlap, model=store.model)
    cache = Path(store.persist_dir) / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    by_file = {}
    for doc in load_all_documents(data_dir):
        by_file.setdefault(doc.metadata["source"], []).append(doc)

    vectors, metadata, embedded = [], [], 0
    for source, docs in sorted(by_file.items()):
        settings = f"{source}|{store.embedding_model}|{store.chunk_size}|{store.chunk_overlap}"
        key = hashlib.sha256(settings.encode() + Path(source).read_bytes()).hexdigest()
        path = cache / f"{key}.pkl"
        if path.exists():
            vecs, metas = pickle.loads(path.read_bytes())
        else:
            chunks = pipe.chunk_documents(docs)
            if not chunks:
                continue
            vecs = np.asarray(pipe.embed_chunks(chunks), dtype="float32")
            metas = [{"text": c.page_content, "source": source, "page": c.metadata.get("page")}
                     for c in chunks]
            path.write_bytes(pickle.dumps((vecs, metas)))
            embedded += 1
        vectors.append(vecs)
        metadata.extend(metas)

    if not vectors:
        raise ValueError(f"No text found in {data_dir}")
    store.index, store.metadata = None, []
    store.add_embeddings(np.vstack(vectors), metadata)
    store.save()
    store.bm25 = BM25([m["text"] for m in metadata])
    log.info(f"Embedded {embedded} of {len(by_file)} files; the rest came from the cache.")