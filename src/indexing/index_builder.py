
import json
import logging
from pathlib import Path
from src.embeddings.embedding_pipeline import EmbeddingPipeline
from src.indexing.faiss_index import FaissIndexWrapper
from src.indexing.metadata_store import MetadataStore

logger = logging.getLogger(__name__)

class IndexBuilder:
    def __init__(self, config_path: str | Path = None):
        """
        Orchestration controller gluing text vectors to physical indexing boundaries.
        """
        self.embedding_pipeline = EmbeddingPipeline(config_path=config_path)
        # BGE-base-en-v1.5 utilizes a standard 768-dimension dense geometric representation
        self.faiss_wrapper = FaissIndexWrapper(dimension=768)
        self.metadata_store = MetadataStore()

    def construct_index_from_processed_dirs(self, sections_base_dir: str | Path, tables_base_dir: str | Path) -> int:
        """
        Scans, chunks, and compiles all local text fragments and tables.
        """
        sec_path = Path(sections_base_dir)
        tbl_path = Path(tables_base_dir)

        all_chunks = []

        # Import your section chunker to process the raw text files on the fly
        from src.chunking.section_chunker import SectionChunker
        chunker = SectionChunker(chunk_size_words=400, overlap_size_words=50)

        # 1. Gather and chunk all parent narrative text files
        logger.info("[*] Extracting and chunking processed structural narrative text nodes...")
        for txt_file in sec_path.glob("**/*.txt"):
            if txt_file.name.startswith("."):
                continue

            try:
                # Infer metadata back from directory name (e.g., NVDA_10-K_2026)
                doc_id = txt_file.parent.name
                parts = doc_id.split("_")
                base_meta = {
                    "ticker": parts[0] if len(parts) > 0 else "UNKNOWN",
                    "filing_type": parts[1] if len(parts) > 1 else "UNKNOWN",
                    "year": int(parts[2]) if len(parts) > 2 else None
                }
                section_name = txt_file.stem.replace("_", " ")

                with open(txt_file, "r", encoding="utf-8") as f:
                    raw_text = f.read()

                if raw_text.strip():
                    # Generate the proper dictionary chunks dynamically
                    text_chunks = chunker.chunk_section(
                        section_name=section_name,
                        text=raw_text,
                        base_metadata=base_meta
                    )
                    all_chunks.extend(text_chunks)

            except Exception as e:
                logger.error(f"[!] Failed to chunk narrative text file at {txt_file}: {e}")

        # 2. Gather all child table chunks
        logger.info("[*] Extracting processed tabular structural metric sheets...")
        for json_file in tbl_path.glob("**/extracted_tables.json"):
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    table_data = json.load(f)

                    # Ensure table chunks carry over base metadata properties
                    doc_id = json_file.parent.name
                    parts = doc_id.split("_")
                    base_meta = {
                        "ticker": parts[0] if len(parts) > 0 else "UNKNOWN",
                        "filing_type": parts[1] if len(parts) > 1 else "UNKNOWN",
                        "year": int(parts[2]) if len(parts) > 2 else None
                    }

                    from src.chunking.table_chunker import TableChunker
                    t_chunker = TableChunker()

                    if isinstance(table_data, list):
                        table_chunks = t_chunker.batch_process_tables(table_data, base_meta)
                        all_chunks.extend(table_chunks)
            except Exception as e:
                logger.error(f"[!] Failed to parse tabular data array structure at {json_file}: {e}")

        if not all_chunks:
            logger.warning("[!] Zero document fragments discovered across targeted data tracking trees.")
            return 0

        logger.info(f"[+] Aggregated {len(all_chunks)} total corporate chunks (Text + Tables) for processing.")

        # 3. Process strings through the embedding layer pipeline
        vectors, metadata_packets = self.embedding_pipeline.execute(all_chunks)

        if vectors.size == 0:
            logger.warning("[!] Empty vector arrays returned from generation pipeline stack.")
            return 0

        # 4. Enforce indexing alignments across storage components
        start_idx = self.faiss_wrapper.index.ntotal
        self.faiss_wrapper.add_vectors(vectors)
        self.metadata_store.add_metadata_batch(start_idx, metadata_packets)

        return self.faiss_wrapper.index.ntotal

    def export_index_artifacts(self, output_directory: str | Path):
        """Serializes the final vector and metadata store artifacts to disk."""
        out_dir = Path(output_directory)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Output filenames matched precisely to requirements
        self.faiss_wrapper.save(out_dir / "index.faiss")
        self.metadata_store.save(out_dir / "index.pkl")
        logger.info(f"[✓] Index artifacts successfully saved inside destination path: {out_dir}")


