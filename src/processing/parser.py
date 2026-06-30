
from pathlib import Path
import json
import os
from src.processing.document_cleaner import DocumentCleaner
from src.processing.table_extractor import TableExtractor
from src.processing.section_splitter import SectionSplitter
from src.processing.metadata_tagger import MetadataTagger

class FinancialReportParser:
    def __init__(self):
        self.cleaner = DocumentCleaner()
        self.table_extractor = TableExtractor()
        self.splitter = SectionSplitter()
        self.tagger = MetadataTagger()

    def parse_filing(self, file_path: str | Path) -> dict:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Filing not found at destination path location: {file_path}")

        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            raw_content = f.read()

        # 1. Capture base tracking parameters from the target storage structures
        base_meta = self.tagger.extract_from_path(path)

        # 2. Strip system noise, scripts, styles, and XBRL code wrappers
        cleaned_html = self.cleaner.clean_html(raw_content)

        # 3. Pull financial data arrays out into Markdown structures and substitute anchor IDs
        html_with_placeholders, tables = self.table_extractor.extract_and_replace_tables(cleaned_html)

        # 4. Strip out remaining non-tabular HTML tags to get pure text content
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html_with_placeholders, "lxml")
        raw_text = soup.get_text(separator="\n")

        # 5. Segment document text safely by statutory SEC section divisions
        segmented_sections = self.splitter.split_filing(raw_text)

        # 6. Apply fine text formatting normalizations across each structural section
        final_sections = {}
        for section_name, section_text in segmented_sections.items():
            final_sections[section_name] = self.cleaner.normalize_text(section_text)

        return {
            "metadata": base_meta,
            "sections": final_sections,
            "tables": tables
        }


