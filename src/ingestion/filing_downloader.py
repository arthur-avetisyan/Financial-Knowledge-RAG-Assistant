
import os
import sys
from pathlib import Path
from sec_edgar_downloader import Downloader

def get_project_root() -> Path:
    """Returns the absolute path to the project root directory."""
    return Path(__file__).resolve().parents[2]

def download_company_filings(tickers: list = None, limit_10k: int = 1, limit_10q: int = 3):
    root_dir = get_project_root()
    download_target_dir = root_dir / "data" / "raw" / "sec_filings"
    os.makedirs(download_target_dir, exist_ok=True)

    # Default baseline list of 10 diversified companies if none are passed
    if tickers is None:
        tickers = ["NVDA", "AAPL", "AMZN","TSLA"]

    # SEC User-Agent compliance metrics
    company_identifier = "ArthurFinTechLab"
    email_identifier = "avetisyanartur97@gmail.com"

    print(f"[*] Initializing SEC Edgar Downloader...")
    print(f"[*] Target Directory: {download_target_dir}")

    downloader = Downloader(company_identifier, email_identifier, download_target_dir)

    for ticker in tickers:
        print("\n" + "=" * 60)
        print(f"[*] Processing data stream for: {ticker}")
        print("=" * 60)

        try:
            # Download Annual Reports (10-K)
            if limit_10k > 0:
                print(f"[+] Fetching the latest {limit_10k} 10-K filing(s)...")
                downloader.get("10-K", ticker, limit=limit_10k, download_details=True)

            # Download Quarterly Reports (10-Q)
            if limit_10q > 0:
                print(f"[+] Fetching the latest {limit_10q} 10-Q filing(s)...")
                downloader.get("10-Q", ticker, limit=limit_10q, download_details=True)

            print(f"[✔] Successfully downloaded data packages for {ticker}")

        except Exception as e:
            print(f"[✘] Error downloading filings for {ticker}: {str(e)}", file=sys.stderr)

    print("\n[✔] SEC Ingestion Sequence Completed Successfully.")


