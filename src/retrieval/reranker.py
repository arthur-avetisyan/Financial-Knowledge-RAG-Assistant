
import logging
import numpy as np
from pathlib import Path
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base", device: str = "cpu"):
        # Executes intensive cross-attention matching for exact context re-ranking.
        logger.info(f"[*] Spinning up Cross-Encoder layer: {model_name} on device: {device}")
        self.model = CrossEncoder(model_name, device=device)

    def rerank(self, query: str, documents: list[dict], top_n: int = 5) -> list[dict]:
        # Re-scores a candidate list of chunks using deep cross-attention layers.
        if not documents:
            return []

        # Construct raw sequence pairs: [ [query, doc1_text], [query, doc2_text], ... ]
        pairs = [[query, doc["text"]] for doc in documents]

        # Predict logits matrix scores directly
        scores = self.model.predict(pairs)

        # Inject new prioritized weights into document records
        for i, score in enumerate(scores):
            documents[i]["rerank_score"] = float(score)

        # Sort elements by descending cross-attention matching scores
        reranked_docs = sorted(documents, key=lambda x: x["rerank_score"], reverse=True)

        # Soft-normalize scores to a standard bounded range for confidence auditing downstream
        for doc in reranked_docs:
            # Apply Sigmoid proxy normalization mapping for bge-reranker logits
            doc["confidence_score"] = 1.0 / (1.0 + np.exp(-doc["rerank_score"]))

        logger.info(f"[✓] Reranking complete. Surface context trimmed to top {min(top_n, len(reranked_docs))} items.")
        return reranked_docs[:top_n]


