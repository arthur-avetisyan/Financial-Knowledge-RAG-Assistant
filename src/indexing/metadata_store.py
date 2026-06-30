
import pickle
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

class MetadataStore:
    def __init__(self):
        """
        Manages the localized key-value serialization wrapper for document tracking structures.
        Maps sequential FAISS matrix indices to real text and context properties.
        """
        self.store: dict[int, dict] = {}

    def add_metadata_batch(self, start_idx: int, metadata_packets: list[dict]):
        """Maps a sequence of tracking packets to their absolute structural index locations."""
        for offset, packet in enumerate(metadata_packets):
            global_idx = start_idx + offset
            self.store[global_idx] = packet
        logger.info(f"[+] Loaded {len(metadata_packets)} metadata documents into registration map.")

    def get_metadata(self, index_id: int) -> dict | None:
        """Retrieves document properties mapped to a specific numerical coordinate ID."""
        return self.store.get(index_id, None)

    def save(self, output_path: str | Path):
        """Serializes the unified metadata object list dictionary tracking matrix using Pickle."""
        with open(output_path, "wb") as f:
            pickle.dump(self.store, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info(f"[✓] Metadata catalog written to storage target destination: {output_path}")

    def load(self, input_path: str | Path):
        """Hydrates the localized metadata register catalog map straight back into memory."""
        path = Path(input_path)
        if not path.exists():
            raise FileNotFoundError(f"[✘] Metadata store catalog file not found at: {path}")
        with open(path, "rb") as f:
            self.store = pickle.load(f)
        logger.info(f"[✓] Hydrated metadata catalog store containing {len(self.store)} records.")




