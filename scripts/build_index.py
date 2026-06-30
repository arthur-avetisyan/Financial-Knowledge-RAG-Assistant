
import os
import sys
import logging
from pathlib import Path

# Configure systemic logging formatting outputs before triggering imports
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("build_index_script")

# Align workspace system variables dynamically across environments
project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.indexing.index_builder import IndexBuilder

def run_indexing_sequence():
    logger.info("=" * 70)
    logger.info("[*] Initializing Vector Generation & Indexing Pipeline Sequence...")
    logger.info("=" * 70)

    root = Path(project_root)

    # Define tracking locations across your exact repository structure
    config_path = root / "configs" / "embedding_config.yaml"
    sections_dir = root / "data" / "processed" / "sections"
    tables_dir = root / "data" / "processed" / "tables"
    output_dir = root / "data" / "embeddings"

    # Enforce basic pre-execution path dependency checks
    if not sections_dir.exists() or not tables_dir.exists():
        logger.error("[✘] Execution aborted. Processed document data trees do not exist on disk.")
        logger.error("    Please execute `python scripts/process_filings.py` prior to initializing this script.")
        sys.exit(1)

    try:
        # Initialize execution modules
        builder = IndexBuilder(config_path=config_path)

        # Ingest files and update the vector index
        total_vectors = builder.construct_index_from_processed_dirs(
            sections_base_dir=sections_dir,
            tables_base_dir=tables_dir
        )

        if total_vectors > 0:
            # Export the final runtime assets to disk
            logger.info(f"[*] Serializing compilation results across output path targets...")
            builder.export_index_artifacts(output_dir)
            logger.info(
                f"[✓] Indexing generation pipeline finished successfully. Total elements stored: {total_vectors}")
        else:
            logger.error("[✘] System built an empty vector index matrix footprint. Verification required.")

    except Exception as e:
        logger.critical(f"[✘] Critical system exception caught inside indexing sequence executor: {str(e)}",
                        exc_info=True)
        sys.path.append(project_root)
        sys.exit(1)

if __name__ == "__main__":
    run_indexing_sequence()


