
import re
import logging
from typing import Any, Dict, List
from pydantic import BaseModel
from src.citation.source_grounding import SourceGroundingManager
from src.citation.citation_builder import CitationBuilder

logger = logging.getLogger(__name__)

class CitationValidator:
    """
    Automated execution guardrail that parses downstream Pydantic outputs, audits
    citation accuracy, scrubs hallucinations, and constructs structured audit packages.
    """

    def __init__(self, grounding_manager: SourceGroundingManager):
        self.grounding_manager = grounding_manager

    def validate_and_enrich(self, pydantic_response: BaseModel) -> Dict[str, Any]:
        """
        Parses structured models, strips down invalid tags, verifies lexical
        alignment properties, and exposes a unified production response payload.
        """
        # Deep copy data structure to dictionary layout to allow inline manipulation
        raw_data_map = pydantic_response.model_dump()
        active_citations_manifest = {}

        # Walk properties recursively
        self._traverse_and_audit(raw_data_map, active_citations_manifest)

        return {
            "status": "VERIFIED" if active_citations_manifest else "UNGROUNDED_WARNING",
            "data": raw_data_map,
            "citations": active_citations_manifest
        }

    def _traverse_and_audit(self, node: Any, manifest: Dict[str, str]):
        """Recursively parses structured dictionaries and arrays to track strings containing citation flags."""
        if isinstance(node, dict):
            for key, value in list(node.items()):
                if isinstance(value, (dict, list)):
                    self._traverse_and_audit(value, manifest)
                elif isinstance(value, str):
                    node[key] = self._process_text_node(value, manifest)
        elif isinstance(node, list):
            for index, item in enumerate(node):
                if isinstance(item, (dict, list)):
                    self._traverse_and_audit(item, manifest)
                elif isinstance(item, str):
                    node[index] = self._process_text_node(item, manifest)

    def _process_text_node(self, source_text: str, manifest: Dict[str, str]) -> str:
        """
        Finds occurrences of `[DOC-XXX]` tags, reviews their metadata status
        against tracking parameters, and cleans up hallucinated references.
        """
        # Captures variants like [DOC-001] or inline compound arrays like [DOC-001][DOC-002]
        detected_tags = re.findall(r'\[DOC-(\d+)\]', source_text)

        if not detected_tags:
            return source_text

        for numeric_id in detected_tags:
            expected_token = f"DOC-{numeric_id}"
            associated_metadata = self.grounding_manager.get_metadata_by_id(expected_token)

            if associated_metadata:
                # Compile standard citation text mapping format
                formal_footnote = CitationBuilder.build_citation_string(associated_metadata)
                manifest[expected_token] = formal_footnote

                # Perform optional context semantic constraint validation checks
                # If metric fields exist without clear baseline alignment, flag them in execution traces
                clean_context_clause = source_text.replace(f"[{expected_token}]", "").strip()
                is_grounded = self.grounding_manager.verify_lexical_overlap(
                    extracted_fact=clean_context_clause,
                    source_id=expected_token
                )
                if not is_grounded:
                    logger.warning(
                        f"[!] Weak semantic context alignment detected for token reference: {expected_token}")
            else:
                # Strip token flag out of final analysis if the model hallucinated an invalid key
                logger.error(f"[✘] Hallucinated citation block intercepted and removed from sequence: {expected_token}")
                source_text = source_text.replace(f"[{expected_token}]", "")

        return source_text



