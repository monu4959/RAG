# ingestion/sec_downloader.py

import os
import json
import time
import requests
from pathlib import Path
from loguru import logger
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import (
    SEC_USER_AGENT,
    SEC_BASE_URL,
    SEC_RATE_LIMIT_DELAY,
    TARGET_COMPANIES,
    TARGET_FILINGS,
    MAX_FILINGS_PER_TYPE,
    DATA_RAW_DIR
)


class SECDownloader:

    def __init__(self):
        self.headers = {
            "User-Agent": SEC_USER_AGENT,
            "Accept-Encoding": "gzip, deflate",
            "Host": "data.sec.gov"
        }
        self.raw_dir = Path(DATA_RAW_DIR)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"SECDownloader ready — saving to {self.raw_dir}")

    # ----------------------------------------------------------------
    # STEP 1: Fetch the list of all filings for a company
    # ----------------------------------------------------------------
    def get_filings_metadata(self, cik: str) -> dict | None:
        """
        Calls the SEC EDGAR submissions endpoint.
        Returns a big JSON with every filing the company has ever made.

        Example URL:
        https://data.sec.gov/submissions/CIK0000320193.json  (Apple)
        """
        cik_padded = cik.zfill(10)  # SEC requires exactly 10 digits
        url = f"{SEC_BASE_URL}/submissions/CIK{cik_padded}.json"

        logger.info(f"Fetching metadata from: {url}")

        try:
            time.sleep(SEC_RATE_LIMIT_DELAY)
            response = requests.get(url, headers=self.headers, timeout=30)
            response.raise_for_status()
            data = response.json()

            company_name = data.get("name", "Unknown")
            total = len(data.get("filings", {}).get("recent", {}).get("form", []))
            logger.success(f"Found {total} total filings for {company_name}")

            return data

        except Exception as e:
            logger.error(f"Failed to fetch metadata for CIK {cik}: {e}")
            return None

    # ----------------------------------------------------------------
    # STEP 2: Filter only the filings we want (10-K and 10-Q)
    # ----------------------------------------------------------------
    def extract_target_filings(self, metadata: dict) -> list:
        """
        From the full filing list, keep only 10-K and 10-Q
        up to MAX_FILINGS_PER_TYPE each.

        Returns a list of dicts like:
        {
            "form": "10-K",
            "filing_date": "2024-11-01",
            "accession_number": "0000320193-24-000123",
            "primary_document": "aapl-20240928.htm"
        }
        """
        recent = metadata.get("filings", {}).get("recent", {})

        forms       = recent.get("form", [])
        dates       = recent.get("filingDate", [])
        accessions  = recent.get("accessionNumber", [])
        primary_docs = recent.get("primaryDocument", [])

        target_filings = []
        counts = {ft: 0 for ft in TARGET_FILINGS}

        # Filings come in newest-first order
        for form, date, accession, doc in zip(forms, dates, accessions, primary_docs):
            if form in TARGET_FILINGS:
                if counts[form] < MAX_FILINGS_PER_TYPE:
                    target_filings.append({
                        "form": form,
                        "filing_date": date,
                        "accession_number": accession,
                        "primary_document": doc
                    })
                    counts[form] += 1

        logger.info(f"Selected filings: {counts}")
        return target_filings

    # ----------------------------------------------------------------
    # STEP 3: Build the URL to the actual document
    # ----------------------------------------------------------------
    def build_document_url(self, cik: str, accession_number: str, primary_document: str) -> str:
        """
        SEC stores documents at this URL pattern:
        https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{doc}

        Note: this URL uses www.sec.gov not data.sec.gov
        and the accession number has dashes removed
        """
        cik_clean = str(int(cik))  # remove leading zeros for this URL
        accession_clean = accession_number.replace("-", "")
        return f"https://www.sec.gov/Archives/edgar/data/{cik_clean}/{accession_clean}/{primary_document}"

    # ----------------------------------------------------------------
    # STEP 4: Download and save a single filing
    # ----------------------------------------------------------------
    def download_filing(self, ticker: str, cik: str, filing: dict) -> str | None:
        """
        Downloads one filing document and saves it to:
        data/raw/{TICKER}/{FORM}/{DATE}.htm
        Also saves a metadata JSON alongside it.
        """
        form   = filing["form"]
        date   = filing["filing_date"]
        accession = filing["accession_number"]
        doc    = filing["primary_document"]

        # Create save directory
        save_dir = self.raw_dir / ticker / form
        save_dir.mkdir(parents=True, exist_ok=True)

        # Save path
        ext = Path(doc).suffix or ".htm"
        save_path = save_dir / f"{date}{ext}"

        # Skip if already downloaded
        if save_path.exists():
            logger.info(f"Already downloaded — skipping: {save_path.name}")
            return str(save_path)

        # Build URL and download
        url = self.build_document_url(cik, accession, doc)

        try:
            time.sleep(SEC_RATE_LIMIT_DELAY)

            # Note: document downloads use www.sec.gov not data.sec.gov
            # so we need different headers here
            headers = {
                "User-Agent": SEC_USER_AGENT,
                "Accept-Encoding": "gzip, deflate",
            }
            response = requests.get(url, headers=headers, timeout=60)
            response.raise_for_status()

            # Save the filing
            with open(save_path, "w", encoding="utf-8", errors="replace") as f:
                f.write(response.text)

            # Save metadata JSON alongside it
            meta_path = save_dir / f"{date}_metadata.json"
            with open(meta_path, "w") as f:
                json.dump({
                    "ticker": ticker,
                    "cik": cik,
                    "form": form,
                    "filing_date": date,
                    "accession_number": accession,
                    "primary_document": doc,
                    "url": url,
                    "local_path": str(save_path)
                }, f, indent=2)

            logger.success(f"Saved: {ticker}/{form}/{date}{ext}")
            return str(save_path)

        except Exception as e:
            logger.error(f"Failed to download {ticker} {form} {date}: {e}")
            return None

    # ----------------------------------------------------------------
    # STEP 5: Download all filings for one company
    # ----------------------------------------------------------------
    def download_company(self, ticker: str, cik: str) -> list:
        """
        Runs the full pipeline for one company.
        Returns list of local file paths that were saved.
        """
        logger.info(f"\n{'='*40}")
        logger.info(f"Starting: {ticker}")
        logger.info(f"{'='*40}")

        metadata = self.get_filings_metadata(cik)
        if not metadata:
            return []

        filings = self.extract_target_filings(metadata)
        if not filings:
            logger.warning(f"No target filings found for {ticker}")
            return []

        downloaded = []
        for filing in tqdm(filings, desc=f"Downloading {ticker}"):
            path = self.download_filing(ticker, cik, filing)
            if path:
                downloaded.append(path)

        logger.success(f"Finished {ticker}: {len(downloaded)}/{len(filings)} files saved")
        return downloaded


# ----------------------------------------------------------------
# Run this file directly to download Apple + Microsoft
# ----------------------------------------------------------------
if __name__ == "__main__":
    downloader = SECDownloader()

    # Start with just AAPL and MSFT to validate everything works
    starter = {
        "AAPL": TARGET_COMPANIES["AAPL"],
        "MSFT": TARGET_COMPANIES["MSFT"]
    }

    all_paths = {}
    for ticker, cik in starter.items():
        paths = downloader.download_company(ticker, cik)
        all_paths[ticker] = paths

    # Summary
    print("\n" + "="*40)
    print("DOWNLOAD COMPLETE")
    print("="*40)
    for ticker, paths in all_paths.items():
        print(f"{ticker}: {len(paths)} files downloaded")