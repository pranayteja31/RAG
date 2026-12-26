import logging

from src.search import RAGSearch

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    rag = RAGSearch()
    print(rag.search_and_summarize("What is attention mechanism?", top_k=3))