import faiss
import numpy as np


class VectorStore:
    """FAISS inner-product index over L2-normalised embeddings (= cosine)."""

    def __init__(self):
        self.index = None
        self.documents = []

    def build(self, embeddings, documents):
        embeddings = np.asarray(embeddings, dtype="float32")
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        self.documents = documents

    def search(self, query_embedding, k=3):
        if self.index is None or not self.documents:
            return []
        # FAISS pads with idx = -1 when k > number of vectors, which would
        # silently return documents[-1]. Clamp k and skip padding.
        k = min(k, len(self.documents))
        query = np.asarray([query_embedding], dtype="float32")
        scores, indexes = self.index.search(query, k)

        results = []
        for score, idx in zip(scores[0], indexes[0]):
            if idx < 0:
                continue
            results.append({"score": float(score), "document": self.documents[idx]})
        return results
