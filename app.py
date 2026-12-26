from src.search import RAGSearch

if __name__ == "__main__":
    rag = RAGSearch()
    print(rag.search_and_summarize("What is attention mechanism?", top_k=3))