
import logging
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

class EmbeddingGenerator:
    def __init__(self, model_loader, batch_size: int = 32, normalize: bool = True):
        # Handles batch vector operations across raw textual representations.
        self.model: SentenceTransformer = model_loader.get_model()
        self.batch_size = batch_size
        self.normalize = normalize

    def generate_embeddings(self, texts: list[str]) -> np.ndarray:
        """
        Generates dense vector representations from an input text list.
        Returns:
            np.ndarray: A 2D array matrix of dimensions (num_texts, embedding_dim)
        """
        if not texts:
            logger.warning("[!] Received empty text list payload for embedding generation.")
            return np.empty((0, self.model.get_embedding_dimension()), dtype=np.float32)

        try:
            logger.info(f"[*] Extracting embeddings for {len(texts)} chunks (Batch Size: {self.batch_size})...")

            embeddings = self.model.encode(
                sentences=texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=self.normalize  # Computes unit vectors matching L2 parameters
            )

            return embeddings.astype(np.float32)
        except Exception as e:
            logger.error(f"[✘] Error executing batch vector operations: {str(e)}")
            raise e


