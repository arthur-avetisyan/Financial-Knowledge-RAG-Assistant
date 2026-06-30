
import re

class SectionSplitter:
    def __init__(self):
        # Broad regex signatures matching common structural boundaries for Item divisions
        self.item_patterns = {
            "Item 1": re.compile(r'Item\s+1\.\s+Business', re.IGNORECASE),
            "Item 1A": re.compile(r'Item\s+1A\.\s+Risk\s+Factors', re.IGNORECASE),
            "Item 7": re.compile(r'Item\s+7\.\s+Management\'s\s+Discussion\s+and\s+Analysis', re.IGNORECASE),
            "Item 8": re.compile(r'Item\s+8\.\s+Financial\s+Statements', re.IGNORECASE)
        }

    def split_filing(self, text: str) -> dict[str, str]:
        """
        Segments a continuous text stream into separated dictionary mappings by key structural SEC items.
        """
        sections = {}
        sorted_markers = []

        # Discover indexing offsets for all target items
        for item_name, pattern in self.item_patterns.items():
            for match in pattern.finditer(text):
                # Guard rails to avoid accidentally catching Table of Content references
                start_idx = match.start()
                context_window = text[max(0, start_idx - 40):start_idx]
                if "toc" in context_window.lower() or "table of contents" in context_window.lower():
                    continue
                sorted_markers.append((start_idx, item_name))

        # Sort found checkpoints linearly by appearance order in the doc
        sorted_markers.sort(key=lambda x: x[0])

        if not sorted_markers:
            # Fallback if parsing fails: return the whole document as a general body text block
            return {"FULL_DOCUMENT": text}

        # Segment text between the found checkpoint bounds
        for i in range(len(sorted_markers)):
            current_start, current_item = sorted_markers[i]
            if i + 1 < len(sorted_markers):
                end_idx = sorted_markers[i + 1][0]
                sections[current_item] = text[current_start:end_idx]
            else:
                sections[current_item] = text[current_start:]

        return sections


