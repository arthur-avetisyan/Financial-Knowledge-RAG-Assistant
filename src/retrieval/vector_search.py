
import logging
import numpy as np
from pathlib import Path
from src.indexing.faiss_index import FaissIndexWrapper
from src.indexing.metadata_store import MetadataStore
from src.embeddings.embedding_pipeline import EmbeddingPipeline

logger = logging.getLogger(__name__)

class VectorSearchEngine:
    def __init__(self, index_dir: str | Path, config_path: str | Path = None):
        # Handles dense vector semantic retrieval by querying the FAISS index.
        self.index_dir = Path(index_dir)
        self.embedding_pipeline = EmbeddingPipeline(config_path=config_path)

        self.faiss_wrapper = FaissIndexWrapper()
        self.metadata_store = MetadataStore()
        self._hydrate_indices()

    def _hydrate_indices(self):
        """Loads index files directly from disk into memory."""
        faiss_path = self.index_dir / "index.faiss"
        pkl_path = self.index_dir / "index.pkl"

        if not faiss_path.exists() or not pkl_path.exists():
            raise FileNotFoundError(f"[✘] Index artifacts missing in directory: {self.index_dir}")

        self.faiss_wrapper.load(faiss_path)
        self.metadata_store.load(pkl_path)
        logger.info("[✓] Dense Vector search index successfully hydrated in memory.")

    def search(self, query: str, top_k: int = 20, metadata_filter: dict = None) -> list[dict]:
        # Executes semantic vector lookups with optional hard metadata pre/post filtering.
        # 1. Transform the string query into a normalized vector array
        # EmbeddingPipeline expects a list of chunks, so we create a temporary pseudo-chunk
        pseudo_chunk = [{"text": query, "chunk_id": "query", "metadata": {}}]
        vectors, _ = self.embedding_pipeline.execute(pseudo_chunk)
        query_vector = vectors[0]

        # 2. Search raw FAISS space
        # We query for more elements if a filter is active to prevent under-hydration
        search_k = top_k * 3 if metadata_filter else top_k
        scores, indices = self.faiss_wrapper.search_vectors(query_vector, top_k=search_k)

        results = []
        for score, idx in zip(scores, indices):
            if idx == -1:
                continue

            meta = self.metadata_store.get_metadata(idx)
            if not meta:
                continue

            # Apply strict metadata attribute matching if requested
            if metadata_filter:
                match = True
                for key, val in metadata_filter.items():
                    if meta.get(key) != val:
                        match = False
                        break
                if not match:
                    continue

            # Format uniform document output schema
            results.append({
                "chunk_id": meta.get("chunk_id"),
                "text": meta.get("raw_text"),
                "score": float(score),  # Inner Product score equivalent to Cosine Sim
                "metadata": {k: v for k, v in meta.items() if k != "raw_text"}
            })

            if len(results) >= top_k:
                break

        return results

