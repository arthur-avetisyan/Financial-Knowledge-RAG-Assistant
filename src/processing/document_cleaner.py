
import re
import unidecode
from bs4 import BeautifulSoup

class DocumentCleaner:
    def __init__(self):
        pass

    def clean_html(self, raw_html: str) -> str:
        if not raw_html:
            return ""

        # Remove XBRL taxonomy blocks and inline data structures
        raw_html = re.sub(r'<xbrl[^>]*>.*?</xbrl>', '', raw_html, flags=re.DOTALL | re.IGNORECASE)
        raw_html = re.sub(r'<ix:[^>]*>.*?</ix:[^>]*>', '', raw_html, flags=re.DOTALL | re.IGNORECASE)

        soup = BeautifulSoup(raw_html, "lxml")

        # Remove style blocks, scripts, and head metadata
        for element in soup(["style", "script", "head", "title", "meta"]):
            element.decompose()

        return str(soup)

    def normalize_text(self, text: str) -> str:
        # Cleans up raw extracted text for vector embeddings and semantic search.
        if not text:
            return ""

        # Convert unicode characters (like \xa0) to standard ASCII equivalents
        text = unidecode.unidecode(text)

        # Collapse multiple spaces and line breaks into standard clean formatting
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\n\s*\n', '\n\n', text)

        return text.strip()



