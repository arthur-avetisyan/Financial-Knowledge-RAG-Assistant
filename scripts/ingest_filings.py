
import os
import sys
from pathlib import Path

# Add the project root to sys.path so Python can find the `src` module
# when running this script directly from the root directory.
project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.ingestion.filing_downloader import download_company_filings

if __name__ == "__main__":
    print("[*] Launching system ingestion sequence via automation script layer...")

    # Run the core downloader logic
    download_company_filings()



