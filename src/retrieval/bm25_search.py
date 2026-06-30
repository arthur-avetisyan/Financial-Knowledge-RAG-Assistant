
import logging
from pathlib import Path
from rank_bm25 import BM25Okapi
from src.indexing.metadata_store import MetadataStore

logger = logging.getLogger(__name__)

class BM25SearchEngine:
    def __init__(self, index_dir: str | Path):
        # In-memory lexical precision search engine leveraging the rank_bm25 token framework.
        self.index_dir = Path(index_dir)
        self.metadata_store = MetadataStore()

        self.corpus_metadata = []
        self.corpus_tokens = []
        self.bm25 = None

        self._build_lexical_index()

    def _tokenize(self, text: str) -> list[str]:
        """Simple deterministic word tokenizer normalized by case."""
        if not text:
            return []
        return text.lower().translate(str.maketrans("", "", r'!@#$%^&*()[]{}|;:",.<>/?`~_-+=')).split()

    def _build_lexical_index(self):
        """Hydrates text directly from the metadata catalog into the BM25 dictionary."""
        pkl_path = self.index_dir / "index.pkl"
        if not pkl_path.exists():
            raise FileNotFoundError(f"[✘] Metadata catalog file missing for BM25 construction: {pkl_path}")

        self.metadata_store.load(pkl_path)

        # Traverse the sequential storage index slots linearly
        for idx in sorted(self.metadata_store.store.keys()):
            meta = self.metadata_store.get_metadata(idx)
            raw_text = meta.get("raw_text", "")

            self.corpus_tokens.append(self._tokenize(raw_text))
            self.corpus_metadata.append(meta)

        if self.corpus_tokens:
            self.bm25 = BM25Okapi(self.corpus_tokens)
            logger.info(f"[✓] Lexical BM25 search space built over {len(self.corpus_tokens)} chunks.")

    def search(self, query: str, top_k: int = 20, metadata_filter: dict = None) -> list[dict]:
        # Runs a lexical search against the tokenized corporate text chunks.
        if not self.bm25:
            return []

        query_tokens = self._tokenize(query)
        raw_scores = self.bm25.get_scores(query_tokens)

        # Sort indexes by descending lexical match score
        ranked_indices = sorted(range(len(raw_scores)), key=lambda i: raw_scores[i], reverse=True)

        results = []
        for idx in ranked_indices:
            score = raw_scores[idx]
            if score <= 0.0:  # Skip zero keyword overlap segments
                continue

            meta = self.corpus_metadata[idx]

            # Apply metadata filters
            if metadata_filter:
                match = True
                for key, val in metadata_filter.items():
                    if meta.get(key) != val:
                        match = False
                        break
                if not match:
                    continue

            results.append({
                "chunk_id": meta.get("chunk_id"),
                "text": meta.get("raw_text"),
                "score": float(score),
                "metadata": {k: v for k, v in meta.items() if k != "raw_text"}
            })

            if len(results) >= top_k:
                break

        return results



