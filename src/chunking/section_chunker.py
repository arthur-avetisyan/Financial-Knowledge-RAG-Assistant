
import re
import uuid
import logging
from src.chunking.overlap_manager import OverlapManager

logger = logging.getLogger(__name__)

class SectionChunker:
    def __init__(self, chunk_size_words: int = 400, overlap_size_words: int = 50):
        self.chunk_size = chunk_size_words
        self.overlap_size = overlap_size_words
        self.overlap_manager = OverlapManager(default_overlap_size=overlap_size_words)

    def chunk_section(self, section_name: str, text: str, base_metadata: dict, table_lookup: dict = None) -> list[dict]:
        if not text:
            return []

        words = text.split()
        chunks = []
        current_idx = 0
        total_words = len(words)

        # Build section-specific metadata mapping
        section_metadata = base_metadata.copy()
        section_metadata.update({
            "section_name": section_name,
            "chunk_type": "text"
        })

        previous_overlap_words = []

        while current_idx < total_words:
            # Squeeze a clean target segment window slice
            end_idx = min(current_idx + self.chunk_size, total_words)
            window_words = words[current_idx:end_idx]

            primary_text = " ".join(window_words)
            overlap_prefix = " ".join(previous_overlap_words)

            # Formulate full contextual continuous string
            combined_text = self.overlap_manager.merge_chunks_safely(primary_text, overlap_prefix)

            # Resolve dynamic inline structural tables if present
            resolved_text = self._resolve_table_placeholders(combined_text, table_lookup)

            # Assemble finalized node configuration
            chunk_id = f"chunk_{section_name.lower().replace(' ', '_')}_{uuid.uuid4().hex[:8]}"
            chunk_meta = section_metadata.copy()
            chunk_meta.update({
                "chunk_id": chunk_id,
                "word_count": len(window_words) + len(previous_overlap_words)
            })

            chunks.append({
                "chunk_id": chunk_id,
                "text": resolved_text,
                "metadata": chunk_meta
            })

            # Calculate next sliding indices via OverlapManager
            previous_overlap_words = window_words[-self.overlap_size:] if len(
                window_words) > self.overlap_size else window_words
            current_idx += (self.chunk_size - self.overlap_size) if (end_idx < total_words) else self.chunk_size

        return chunks

    def _resolve_table_placeholders(self, text: str, table_lookup: dict) -> str:
        """
        Locates {{TABLE_X}} template patterns and safely weaves
        structural data directly into the raw text block.
        """
        if not table_lookup:
            return text

        pattern = r'\{\{TABLE_(\d+)\}\}'

        def replace_match(match):
            full_match = match.group(0)
            if full_match in table_lookup:
                # Limit size to prevent blowing past context window tokens prematurely
                md = table_lookup[full_match].get("markdown", "")
                if len(md) < 4000:
                    return f"\n\n[Injected Data Structure Table Reference Start]\n{md}\n[Injected Data Structure Table Reference End]\n\n"
                else:
                    return f"\n\n[Data Structure Reference Link: {full_match} is too dense for inline rendering. Use targeted retrieval layer pipelines.]\n\n"
            return full_match

        return re.sub(pattern, replace_match, text)




