import faiss
import numpy as np
import os
from src.config import EMBEDDING_DIM


class VectorStore:
    """
    Thin wrapper around a FAISS IndexFlatIP index.
    IndexFlatIP = Inner Product (equivalent to cosine sim on normalized vectors).
    """

    def __init__(self, dim: int = EMBEDDING_DIM):
        self.index = faiss.IndexFlatIP(dim)

    def add(self, vectors: list):
        """
        Add a list of embedding vectors to the index.

        Args:
            vectors: List of embedding vectors (each a list of floats)
        """
        arr = np.array(vectors).astype("float32")
        # Normalize so inner product == cosine similarity
        faiss.normalize_L2(arr)
        self.index.add(arr)

    def search(self, query_vector: list, k: int = 5):
        """
        Find the k most similar vectors to the query.

        Args:
            query_vector: Embedding of the query text
            k:            Number of results to return

        Returns:
            List of integer indices into the original document list
        """
        arr = np.array([query_vector]).astype("float32")
        faiss.normalize_L2(arr)
        distances, indices = self.index.search(arr, k)
        return indices[0]

    def search_with_scores(self, query_vector: list, k: int = 5):
        """
        Same as search but also returns similarity scores.

        Returns:
            (indices, scores) — both as lists
        """
        arr = np.array([query_vector]).astype("float32")
        faiss.normalize_L2(arr)
        distances, indices = self.index.search(arr, k)
        return indices[0].tolist(), distances[0].tolist()

    def save(self, path: str):
        """Persist the FAISS index to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        faiss.write_index(self.index, path)

    def load(self, path: str):
        """Load a saved FAISS index from disk."""
        if os.path.exists(path):
            self.index = faiss.read_index(path)
        else:
            raise FileNotFoundError(f"No FAISS index found at: {path}")

    @property
    def size(self) -> int:
        """Number of vectors currently stored."""
        return self.index.ntotal
