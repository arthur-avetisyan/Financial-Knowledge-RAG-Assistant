
import uuid
import logging

logger = logging.getLogger(__name__)

class TableChunker:
    def __init__(self):
        pass

    def chunk_table(self, table_dict: dict, base_metadata: dict) -> dict:
        table_id = table_dict.get("id", "UNKNOWN_ID")
        table_idx = table_dict.get("index", 0)
        markdown_content = table_dict.get("markdown", "")

        # Inject identity headers directly into the text stream so the embedding model
        # understands the semantic relationship of the underlying numerical vectors.
        context_header = (
            f"Company / Ticker: {base_metadata.get('ticker', 'UNKNOWN')}\n"
            f"Filing Statement Type: {base_metadata.get('filing_type', 'UNKNOWN')}\n"
            f"Fiscal Reporting Year: {base_metadata.get('year', 'UNKNOWN')}\n"
            f"Filing Table Structural Anchor: {table_id}\n"
            f"Table Contents Description: Raw financial statement layout indices.\n"
            f"Data Fabric Sequence:\n"
        )

        full_chunk_text = f"{context_header}{markdown_content}"

        # Isolate semantic properties explicitly for metadata storage filtering
        chunk_metadata = base_metadata.copy()
        chunk_metadata.update({
            "chunk_type": "table",
            "table_anchor_id": table_id,
            "table_index": table_idx,
            "chunk_id": f"chunk_table_{uuid.uuid4().hex[:8]}"
        })

        return {
            "chunk_id": chunk_metadata["chunk_id"],
            "text": full_chunk_text,
            "metadata": chunk_metadata
        }

    def batch_process_tables(self, tables_list: list[dict], base_metadata: dict) -> list[dict]:
        processed_chunks = []
        for table in tables_list:
            processed_chunks.append(self.chunk_table(table, base_metadata))
        return processed_chunks


