
import os
import sys
import json
from pathlib import Path

# Align project path variables
project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.processing.parser import FinancialReportParser

def process_and_save_all():
    root = Path(project_root)
    raw_dir = root / "data" / "raw" / "sec_filings" / "sec-edgar-filings"

    # Establish targets matching your exact structural blueprint
    base_processed = root / "data" / "processed"
    parsed_filings_dir = base_processed / "parsed_filings"
    sections_dir = base_processed / "sections"
    tables_dir = base_processed / "tables"

    # Ensure all targeted directories exist on disk
    for d in [parsed_filings_dir, sections_dir, tables_dir]:
        d.mkdir(parents=True, exist_ok=True)

    parser = FinancialReportParser()
    raw_files = list(raw_dir.glob("**/full-submission.txt"))

    if not raw_files:
        print("[✘] No raw submission files detected. Execute ingestion scripts first.")
        return

    print(f"[*] Starting structural processing layer for {len(raw_files)} filings...")

    for file_path in raw_files:
        try:
            # Execute parsing orchestrations
            parsed_data = parser.parse_filing(file_path)
            meta = parsed_data["metadata"]

            # Generate a clean unique primary key for storage naming conventions
            # Example: NVDA_10-K_2024
            doc_id = f"{meta['ticker']}_{meta['filing_type']}_{meta['year']}"
            print(f"[+] Processing system nodes for: {doc_id}")

            # 1. Save Monolithic Parsed Output
            with open(parsed_filings_dir / f"{doc_id}.json", "w", encoding="utf-8") as f:
                json.dump(parsed_data, f, indent=2)

            # 2. Save Section Contents safely isolated
            doc_sections_dir = sections_dir / doc_id
            doc_sections_dir.mkdir(exist_ok=True)
            for sec_name, sec_text in parsed_data["sections"].items():
                safe_sec_name = sec_name.replace(" ", "_")
                with open(doc_sections_dir / f"{safe_sec_name}.txt", "w", encoding="utf-8") as f:
                    f.write(sec_text)

            # 3. Save Isolated Tables Data
            if parsed_data["tables"]:
                doc_tables_dir = tables_dir / doc_id
                doc_tables_dir.mkdir(exist_ok=True)
                with open(doc_tables_dir / "extracted_tables.json", "w", encoding="utf-8") as f:
                    json.dump(parsed_data["tables"], f, indent=2)

        except Exception as e:
            print(f"[✘] Critical compilation error across tracking path {file_path}: {e}", file=sys.stderr)

    print("\n[✔] Data Extraction & Storage Sequence Completed Successfully.")


if __name__ == "__main__":
    process_and_save_all()



