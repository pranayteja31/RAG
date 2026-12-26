import json
import sys
from pathlib import Path
from src.vectordb import FaissVectorStore

def evaluate(search, k=5):
    with open("eval/questions.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    hits = mrr = 0
    for row in rows:
        for rank, r in enumerate(search(row["question"], k), 1):
            m = r["metadata"]
            if Path(m["source"]).name == row["source"] and m["page"] == row["page"]:
                hits += 1
                mrr += 1 / rank
                break
    print(f"recall@{k}={hits / len(rows):.2f}  MRR={mrr / len(rows):.2f}")

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "dense"
    store = FaissVectorStore()
    store.load()
    if mode == "dense":
        search = store.query
    elif mode == "hybrid":
        search = store.hybrid_query
    elif mode == "rerank":
        from src.rerank import rerank
        search = lambda q, k: rerank(store, q, k)
    else:
        sys.exit("Use: dense, hybrid or rerank")
    print(f"mode={mode}")
    evaluate(search)