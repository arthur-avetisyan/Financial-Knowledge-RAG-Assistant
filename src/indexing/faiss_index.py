
import os
import faiss
import logging
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)

class FaissIndexWrapper:
    def __init__(self, dimension: int = 768):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(self.dimension)

    def add_vectors(self, vectors: np.ndarray):
        """Adds a 2D numpy matrix of normalized vectors to the FAISS index."""
        if vectors.size == 0:
            return
        if vectors.shape[1] != self.dimension:
            raise ValueError(f"[✘] Dimension mismatch. Index expects {self.dimension}, got {vectors.shape[1]}")

        # Ensure array is float32 and contiguous in memory for FAISS C++ optimizations
        vectors_contiguous = np.ascontiguousarray(vectors.astype(np.float32))
        self.index.add(vectors_contiguous)
        logger.info(f"[+] Added {vectors.shape[0]} vectors. Total index size: {self.index.ntotal}")

    def search_vectors(self, query_vector: np.ndarray, top_k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """
        Queries the matrix index using an embedded vector input representation.
        Returns:
            tuple: (similarity_scores, matching_indices)
        """
        if query_vector.ndim == 1:
            query_vector = np.expand_dims(query_vector, axis=0)

        query_contiguous = np.ascontiguousarray(query_vector.astype(np.float32))
        scores, indices = self.index.search(query_contiguous, top_k)
        return scores[0], indices[0]

    def save(self, output_path: str | Path):
        """Serializes the raw FAISS C++ vector matrix structure to disk."""
        path_str = str(output_path)
        faiss.write_index(self.index, path_str)
        logger.info(f"[✓] FAISS matrix successfully written to: {path_str}")

    def load(self, input_path: str | Path):
        """Restores a serialized FAISS matrix structure directly into memory."""
        path_str = str(input_path)
        if not os.path.exists(path_str):
            raise FileNotFoundError(f"[✘] FAISS index file not found at: {path_str}")
        self.index = faiss.read_index(path_str)
        logger.info(f"[✓] Loaded FAISS index containing {self.index.ntotal} vectors.")


