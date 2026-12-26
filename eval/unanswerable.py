import json

from src.rerank import rerank
from src.vectordb import FaissVectorStore

OUT_OF_SCOPE = [
    "What is the capital of Australia?",
    "How do I bake sourdough bread?",
    "Who won the 2022 FIFA World Cup?",
    "What is the boiling point of mercury?",
    "How do I renew a passport?",
]

store = FaissVectorStore()
store.load()
with open("eval/questions.jsonl", encoding="utf-8") as f:
    answerable = [json.loads(line)["question"] for line in f if line.strip()]

for name, questions in [("answerable", answerable), ("out of scope", OUT_OF_SCOPE)]:
    scores = sorted(rerank(store, q, 1)[0]["score"] for q in questions)
    print(f"{name}: lowest={scores[0]:.2f} highest={scores[-1]:.2f}")