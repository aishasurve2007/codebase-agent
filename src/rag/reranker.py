from sentence_transformers import CrossEncoder


class Reranker:
    """Cross-encoder reranker: scores (query, chunk) pairs jointly."""

    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)

    def rerank(self, query, results):
        if not results:
            return []
        pairs = [[query, r["document"]["chunk_text"]] for r in results]
        scores = self.model.predict(pairs)
        for r, score in zip(results, scores):
            r["rerank_score"] = float(score)
        results.sort(key=lambda x: x["rerank_score"], reverse=True)
        return results
