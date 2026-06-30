
import yaml
import logging
from pathlib import Path
import numpy as np
from src.embeddings.embedding_models import EmbeddingModelLoader
from src.embeddings.embedding_generator import EmbeddingGenerator

logger = logging.getLogger(__name__)

class EmbeddingPipeline:
    def __init__(self, config_path: str | Path = None):

        self.config = self._load_config(config_path)

        # Load up model architecture constraints
        embed_cfg = self.config.get("embedding", {})
        self.model_loader = EmbeddingModelLoader(
            model_name=embed_cfg.get("model_name", "BAAI/bge-base-en-v1.5"),
            device=embed_cfg.get("device", "auto")
        )

        # Instantiate execution generator matrix mechanics
        self.generator = EmbeddingGenerator(
            model_loader=self.model_loader,
            batch_size=embed_cfg.get("batch_size", 32),
            normalize=embed_cfg.get("normalize_embeddings", True)
        )

    def _load_config(self, config_path: str | Path) -> dict:
        if config_path is None:
            # Fallback pathing lookup relative to this file's position
            config_path = Path(__file__).resolve().parents[2] / "configs" / "app_config.yaml"
            if not config_path.exists():
                config_path = Path(__file__).resolve().parents[2] / "configs" / "embedding_config.yaml"

        try:
            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            logger.warning(f"[!] Target config not parsed cleanly at {config_path}: {e}. Standardizing on defaults.")
            return {}

    def execute(self, chunks: list[dict]) -> tuple[np.ndarray, list[dict]]:
        """
        Processes parsed hierarchical chunks, separating text strings
        from metadata envelopes, and matches computed vector keys together.
        Args:
            chunks (list[dict]): Combined list containing structural text and table dictionaries.
        Returns:
            tuple: (numpy matrix of embeddings, list of downstream metadata matching arrays)
        """
        if not chunks:
            logger.warning("[!] Empty document array passed to the embedding execution layer.")
            return np.empty((0, 768), dtype=np.float32), []

        # Extract only the raw string text components for the vectorizer
        text_payloads = [chunk.get("text", "") for chunk in chunks]

        # Process strings through the underlying matrix layers
        vector_matrix = self.generator.generate_embeddings(text_payloads)

        # Isolate metadata structures for clean serialization downstream
        metadata_payloads = []
        for chunk in chunks:
            meta_packet = chunk.get("metadata", {}).copy()
            # Explicitly carry forward the key identification links established in your chunking phase
            meta_packet["chunk_id"] = chunk.get("chunk_id")
            meta_packet["raw_text"] = chunk.get("text")  # Kept inside for simple LangChain document hydration
            metadata_payloads.append(meta_packet)

        logger.info(f"[✓] Successfully initialized vector fabric matrix shape layout: {vector_matrix.shape}")
        return vector_matrix, metadata_payloads



