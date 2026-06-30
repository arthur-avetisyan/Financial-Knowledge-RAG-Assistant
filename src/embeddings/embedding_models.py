
import os
import torch
import logging
from pathlib import Path
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

class EmbeddingModelLoader:
    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5", device: str = "auto"):
        self.model_name = model_name
        self.device = self._resolve_device(device)
        self.model = self._initialize_model()

    def _resolve_device(self, device_setting: str) -> str:
        # Dynamically detects and allocates available local compute resources.
        setting = device_setting.lower()
        if setting == "auto":
            if torch.cuda.is_available():
                return "cuda"
            elif torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        return device_setting

    def _initialize_model(self) -> SentenceTransformer:
        # Loads the SentenceTransformer model and assigns it to the target device.

        try:
            logger.info(f"[*] Initializing embedding architecture: {self.model_name} on device: {self.device}")

            # SentenceTransformers abstracts the [CLS] pooling signature optimization natively for BGE models
            model = SentenceTransformer(self.model_name, device=self.device)

            # Enforce the explicit BGE max token window limitation
            model.max_seq_length = 512

            return model
        except Exception as e:
            logger.error(f"[✘] Critical error loading embedding model {self.model_name}: {str(e)}")
            raise e

    def get_model(self) -> SentenceTransformer:
        return self.model

    def get_device(self) -> str:
        return self.device



