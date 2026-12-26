import math
import re
from collections import Counter


def tokenize(text):
    return re.findall(r"\w+", text.lower())


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.tf = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.lengths) / len(texts)
        df = Counter(w for c in self.tf for w in c)
        self.idf = {w: math.log(1 + (len(texts) - d + 0.5) / (d + 0.5)) for w, d in df.items()}
        self.k1, self.b = k1, b

    def search(self, query, top_k=20):
        words, scores = tokenize(query), []
        for i, (tf, length) in enumerate(zip(self.tf, self.lengths)):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg)
            s = sum(self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + norm) for w in words if w in tf)
            if s > 0:
                scores.append((s, i))
        return [i for _, i in sorted(scores, reverse=True)[:top_k]]


def rrf(*rankings, k=60):
    scores = Counter()
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            scores[i] += 1 / (k + rank)
    return [i for i, _ in scores.most_common()]