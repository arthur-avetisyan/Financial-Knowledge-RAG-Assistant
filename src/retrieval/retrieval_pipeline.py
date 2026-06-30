
import logging
import yaml
from pathlib import Path
from src.retrieval.vector_search import VectorSearchEngine
from src.retrieval.bm25_search import BM25SearchEngine
from src.retrieval.hybrid_retriever import HybridRankFusionRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.context_compressor import FinancialContextCompressor

logger = logging.getLogger(__name__)

class FinancialRetrievalPipeline:
    def __init__(self, index_directory: str | Path, config_path: str | Path = None):
        # Unified high-precision search controller wrapping the entire modular retrieval sequence.
        self.index_dir = Path(index_directory)
        self.config = self._load_retrieval_config(config_path)

        # Hydrate base execution components
        ret_cfg = self.config.get("retrieval", {})

        self.vector_engine = VectorSearchEngine(self.index_dir, config_path=config_path)
        self.bm25_engine = BM25SearchEngine(self.index_dir)
        self.hybrid_fusion = HybridRankFusionRetriever(rrf_constant=ret_cfg.get("rrf_constant", 60))

        # Hardware auto-routing for Reranker execution bounds
        device = "cuda" if torch_cuda_available_check() else "cpu"
        self.reranker = CrossEncoderReranker(
            model_name=ret_cfg.get("reranker_model", "BAAI/bge-reranker-base"),
            device=ret_cfg.get("device", device)
        )
        self.compressor = FinancialContextCompressor(max_tokens_per_chunk=ret_cfg.get("max_compress_words", 250))

    def _load_retrieval_config(self, config_path: str | Path) -> dict:
        if config_path is None:
            config_path = Path(__file__).resolve().parents[2] / "configs" / "retrieval_config.yaml"
        if not config_path.exists():
            # Return baseline defensive operational metrics if fallback files are missing
            return {"retrieval": {"rrf_constant": 60, "reranker_model": "BAAI/bge-reranker-base",
                                  "max_compress_words": 250}}
        with open(config_path, "r") as f:
            return yaml.safe_load(f)

    def execute_pipeline(self, query: str, ticker: str = None, year: int = None, top_n_final: int = 5) -> list[dict]:
        # Executes end-to-end multi-channel document context extraction.
        logger.info(f"[*] Executing target search vector query routing over string: '{query}'")

        # 1. Map out hard filtering locks if properties are passed down from Query Classifier routing
        metadata_filter = {}
        if ticker:
            metadata_filter["ticker"] = ticker.upper()
        if year:
            metadata_filter["year"] = int(year)

        # 2. Extract dense semantic candidates
        vec_candidates = self.vector_engine.search(query, top_k=30, metadata_filter=metadata_filter)

        # 3. Extract keyword precision candidates
        bm25_candidates = self.bm25_engine.search(query, top_k=30, metadata_filter=metadata_filter)

        # 4. Fuse results using Reciprocal Rank Fusion (RRF)
        fused_pool = self.hybrid_fusion.fuse_results(vec_candidates, bm25_candidates, top_k=25)

        # 5. Apply Cross-Encoder attention re-weighting
        reranked_pool = self.reranker.rerank(query, fused_pool, top_n=top_n_final * 2)

        # 6. Compress context strings to match high-density factual regions
        final_context_payload = self.compressor.compress_context(query, reranked_pool)

        return final_context_payload[:top_n_final]

def torch_cuda_available_check() -> bool:
    """Inline structural safety validator helper mapping torch availability constraints."""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False



