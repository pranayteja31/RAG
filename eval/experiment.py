from eval.run import evaluate
from src.data_loader import load_all_documents
from src.vectordb import FaissVectorStore

docs = load_all_documents("data")
for size, overlap in [(300, 50), (500, 100), (800, 150), (1000, 200)]:
    store = FaissVectorStore(f"faiss_store/exp_{size}", chunk_size=size, chunk_overlap=overlap)
    store.build_from_documents(docs)
    print(f"--- size={size} overlap={overlap}")
    evaluate(store.hybrid_query)