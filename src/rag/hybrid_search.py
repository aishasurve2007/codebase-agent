"""
Hybrid retriever: semantic (FAISS) + keyword (BM25).

The two scores live on different scales -- cosine similarity is in [-1, 1],
BM25 is unbounded (often 10+) -- so mixing the raw numbers lets BM25 drown out
the semantic signal. Each list is min-max normalised to [0, 1] first, then the
weighted scores are summed per chunk, so a chunk found by BOTH retrievers
ranks higher instead of appearing twice.
"""

SEMANTIC_WEIGHT = 0.7
KEYWORD_WEIGHT = 0.3


def _normalise(results):
    if not results:
        return []
    scores = [r["score"] for r in results]
    lo, hi = min(scores), max(scores)
    span = hi - lo
    return [
        {"document": r["document"], "score": (r["score"] - lo) / span if span else 1.0}
        for r in results
    ]


def _key(doc):
    return doc.get("id") or (doc["file"], doc["name"], doc["start_line"])


class HybridRetriever:

    def __init__(self, vector_store, bm25):
        self.vector_store = vector_store
        self.bm25 = bm25

    def search(self, query, query_embedding, k=5):
        semantic = _normalise(self.vector_store.search(query_embedding, k))
        keyword = _normalise(self.bm25.search(query, k))

        merged = {}
        for weight, results in ((SEMANTIC_WEIGHT, semantic), (KEYWORD_WEIGHT, keyword)):
            for r in results:
                key = _key(r["document"])
                if key not in merged:
                    merged[key] = {"document": r["document"], "score": 0.0}
                merged[key]["score"] += weight * r["score"]

        combined = sorted(merged.values(), key=lambda x: x["score"], reverse=True)
        return combined[:k]
