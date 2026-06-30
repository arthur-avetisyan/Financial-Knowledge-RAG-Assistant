
import logging

logger = logging.getLogger(__name__)

class HybridRankFusionRetriever:
    def __init__(self, rrf_constant: int = 60):
        # Merges multichannel search results using the Reciprocal Rank Fusion (RRF) algorithm.
        self.rrf_constant = rrf_constant

    def fuse_results(self, vector_results: list[dict], bm25_results: list[dict], top_k: int = 15) -> list[dict]:
        """
        Applies RRF math to combine dense semantic and lexical candidate pools.
        Formula: RRF_Score = SUM( 1 / (rrf_constant + rank_i) )
        """
        rrf_registry = {}
        document_lookup = {}

        # 1. Process dense vector placements
        for rank, doc in enumerate(vector_results, start=1):
            doc_id = doc["chunk_id"]
            document_lookup[doc_id] = doc
            rrf_registry[doc_id] = rrf_registry.get(doc_id, 0.0) + (1.0 / (self.rrf_constant + rank))

        # 2. Process lexical BM25 placements
        for rank, doc in enumerate(bm25_results, start=1):
            doc_id = doc["chunk_id"]
            document_lookup[doc_id] = doc
            rrf_registry[doc_id] = rrf_registry.get(doc_id, 0.0) + (1.0 / (self.rrf_constant + rank))

        # 3. Sort unified candidate blocks by descending RRF weight
        sorted_docs = sorted(rrf_registry.items(), key=lambda item: item[1], reverse=True)

        fused_results = []
        for doc_id, rrf_score in sorted_docs[:top_k]:
            source_doc = document_lookup[doc_id].copy()
            source_doc["rrf_score"] = rrf_score
            # Maintain traceability of structural retrieval roots
            source_doc["metadata"]["retrieval_origin"] = "hybrid_fusion"
            fused_results.append(source_doc)

        logger.info(f"[*] Hybrid Fusion compiled a finalized candidate set of {len(fused_results)} items.")
        return fused_results


