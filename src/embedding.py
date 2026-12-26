import logging
from typing import List, Any
from langchain_core.documents import Document
from src.chunking import chunk_text
from sentence_transformers import SentenceTransformer
import numpy as np
from src.data_loader import load_all_documents

log = logging.getLogger(__name__)

class EmbeddingPipeline:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", chunk_size: int = 1000, chunk_overlap: int = 200, model = None):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model = model or SentenceTransformer(model_name)
        log.info(f"Loaded embedding model: {model_name}")

    def chunk_documents(self, documents: List[Any]) -> List[Any]:
        chunks = [
            Document(page_content=piece, metadata=dict(doc.metadata))
            for doc in documents
            for piece in chunk_text(doc.page_content, self.chunk_size, self.chunk_overlap)
        ]
        log.info(f"Split {len(documents)} documents into {len(chunks)} chunks.")
        return chunks

    def embed_chunks(self, chunks: List[Any]) -> np.ndarray:
        texts = [chunk.page_content for chunk in chunks]
        log.info(f"Generating embeddings for {len(texts)} chunks...")
        embeddings = self.model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
        log.info(f"Embeddings shape: {embeddings.shape}")
        return embeddings

# Example usage
if __name__ == "__main__":
    
    docs = load_all_documents("data")
    emb_pipe = EmbeddingPipeline()
    chunks = emb_pipe.chunk_documents(docs)
    embeddings = emb_pipe.embed_chunks(chunks)
    print("[INFO] Example embedding:", embeddings[0] if len(embeddings) > 0 else None)