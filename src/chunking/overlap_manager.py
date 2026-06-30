
import logging

logger = logging.getLogger(__name__)

class OverlapManager:
    def __init__(self, default_overlap_size: int = 100):
        """
        Manages rolling overlap context windows between adjacent chunks.
        Operates on word lists to ensure structural text continuity.
        """
        self.default_overlap_size = default_overlap_size

    def generate_overlap_context(self, words: list[str], overlap_size: int = None) -> str:
        """
        Extracts the tail end of a word token collection to serve as the baseline
        prefix context for the subsequent text chunk.
        """
        size = overlap_size if overlap_size is not None else self.default_overlap_size

        if not words:
            return ""

        if len(words) <= size:
            return " ".join(words)

        return " ".join(words[-size:])

    def merge_chunks_safely(self, primary_text: str, overlap_text: str) -> str:
        """
        Ensures smooth textual transitions when prepending context.
        """
        if not overlap_text:
            return primary_text.strip()
        return f"{overlap_text.strip()}\n[Context Continuation]...\n{primary_text.strip()}"



