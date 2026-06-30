
import re
from typing import List, Dict, Any, Tuple
from src.citation.citation_builder import CitationBuilder

class SourceGroundingManager:
    def __init__(self):
        # Maps strict tokens (e.g., 'DOC-001') to metadata definitions and raw text chunks
        self.source_registry: Dict[str, Dict[str, Any]] = {}
        self.text_registry: Dict[str, str] = {}

    def register_retrieved_chunks(self, chunks: List[Dict[str, Any]]) -> str:
        self.source_registry.clear()
        self.text_registry.clear()

        formatted_context_blocks = []

        for index, chunk in enumerate(chunks, start=1):
            source_token = f"DOC-{index:03d}"
            raw_text = chunk.get("text", "").strip()
            metadata = chunk.get("metadata", {})

            # Anchor metadata state inside context tracking registers
            self.source_registry[source_token] = metadata
            self.text_registry[source_token] = raw_text

            # Generate reference footprint tracking metric
            citation_signature = CitationBuilder.build_citation_string(metadata)

            # Encapsulate using deterministic boundaries to ensure section-aware comprehension
            block = (
                f"=== START REFERENCE CONTEXT BLOCK: {source_token} ===\n"
                f"SOURCE ORIGIN: {citation_signature}\n"
                f"CONTENT:\n{raw_text}\n"
                f"=== END REFERENCE CONTEXT BLOCK: {source_token} ===\n"
            )
            formatted_context_blocks.append(block)

        return "\n".join(formatted_context_blocks)

    def get_metadata_by_id(self, source_id: str) -> Dict[str, Any] | None:
        """Retrieves raw structural metadata dictionary records mapped to token references."""
        return self.source_registry.get(source_id, None)

    def verify_lexical_overlap(self, extracted_fact: str, source_id: str, threshold: float = 0.4) -> bool:
        raw_context = self.text_registry.get(source_id)
        if not raw_context or not extracted_fact:
            return False

        # Standardize strings for lexical checking
        clean_fact = re.sub(r'\s+', ' ', extracted_fact.strip().lower())
        clean_context = re.sub(r'\s+', ' ', raw_context.strip().lower())

        if clean_fact in clean_context:
            return True

        # Check token intersection footprint for modified/summarized fields
        fact_tokens = set(clean_fact.split())
        context_tokens = set(clean_context.split())

        if not fact_tokens:
            return False

        intersection = fact_tokens.intersection(context_tokens)
        overlap_ratio = len(intersection) / len(fact_tokens)

        return overlap_ratio >= threshold



