from sentence_transformers import CrossEncoder

_model = None


def rerank(store, query, top_k=5):
    global _model
    if _model is None:  # load once, only when first used
        _model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    found = store.hybrid_query(query, top_k=20)
    scores = _model.predict([(query, r["metadata"]["text"]) for r in found])
    ranked = sorted(zip(scores, found), key=lambda x: x[0], reverse=True)[:top_k]
    return [{**r, "score": float(s)} for s, r in ranked]