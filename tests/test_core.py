import numpy as np
import pytest

import src.vectordb
from src.bm25 import BM25, rrf
from src.chunking import chunk_text
from src.indexer import sync


def test_chunks_cover_the_text_and_respect_size():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = chunk_text(text, size=100, overlap=20)
    assert all(len(c) <= 100 for c in chunks)
    assert chunks[0].startswith("word0") and chunks[-1].endswith("word499")


def test_chunk_edge_cases():
    assert chunk_text("") == []
    assert chunk_text("   ") == []
    assert len(chunk_text("x" * 250, size=100, overlap=10)) == 3


def test_bm25_finds_exact_term():
    bm25 = BM25(["the cat sat", "ColBERT uses late interaction", "dogs run"])
    assert bm25.search("what is colbert") == [1]
    assert bm25.search("zebra") == []


def test_rrf_prefers_items_in_both_rankings():
    assert rrf([1, 2], [2, 3])[0] == 2


class FakeModel:
    def __init__(self, *args, **kwargs):
        pass

    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 4), dtype="float32")


def test_sync_handles_empty_and_unchanged_folders(tmp_path, monkeypatch):
    monkeypatch.setattr(src.vectordb, "SentenceTransformer", FakeModel)
    data = tmp_path / "data"
    data.mkdir()
    store = src.vectordb.FaissVectorStore(str(tmp_path / "store"))
    with pytest.raises(ValueError):
        sync(store, str(data))

    (data / "a.txt").write_text("hello world", encoding="utf-8")
    (data / "broken.pdf").write_bytes(b"not a pdf")
    sync(store, str(data))
    sync(store, str(data))
    assert [m["text"] for m in store.metadata] == ["hello world"]