# ingestion/chunker.py

import os
import json
from pathlib import Path
from loguru import logger
from tqdm import tqdm
import re

import sys
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    DATA_RAW_DIR,
    DATA_PROCESSED_DIR
)


class DocumentChunker:

    def __init__(self):
        self.raw_dir = Path(DATA_RAW_DIR)
        self.processed_dir = Path(DATA_PROCESSED_DIR)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"DocumentChunker ready")
        logger.info(f"Chunk size: {CHUNK_SIZE} | Overlap: {CHUNK_OVERLAP}")

    # ----------------------------------------------------------------
    # STEP 1: Clean raw HTML → plain text
    # ----------------------------------------------------------------
    def clean_html(self, raw_content: str) -> str:
        """
        SEC filings come as messy HTML with embedded XBRL data.
        This strips all tags and extracts only readable text.
        """
        from bs4 import BeautifulSoup

        # Parse HTML
        soup = BeautifulSoup(raw_content, "lxml")

        # Remove tags that add no value
        for tag in soup(["script", "style", "meta", "link",
                        "header", "footer", "nav"]):
            tag.decompose()

        # Remove XBRL/iXBRL tags — these contain machine readable
        # accounting data, not human readable text
        for tag in soup.find_all(True):
            tag_name = tag.name or ""
            # XBRL tags start with ix: or xbrl: or contain namespace prefixes
            if ":" in tag_name:
                tag.decompose()

        # Also remove hidden elements — XBRL data is often hidden
        for tag in soup.find_all(style=re.compile(r'display\s*:\s*none', re.I)):
            tag.decompose()

        for tag in soup.find_all(attrs={"hidden": True}):
            tag.decompose()

        # Get plain text
        text = soup.get_text(separator="\n")

        # Clean up the text
        lines = [line.strip() for line in text.splitlines()]
        lines = [line for line in lines if line]

        # Remove lines that are just special characters or page numbers
        lines = [line for line in lines
                if not re.match(r'^[\-\_\=\*\#\s]+$', line)]
        lines = [line for line in lines if not re.match(r'^\d+$', line)]

        # Remove lines that look like XBRL leftovers
        # These are lines with patterns like "us-gaap:Something" or "2020-06-30"
        # followed by another date or namespace
        cleaned_lines = []
        for line in lines:
            # Skip lines that are pure XBRL namespace references
            if re.match(r'^[a-z\-]+:[A-Za-z]+', line):
                continue
            # Skip lines that are just ISO dates
            if re.match(r'^\d{4}-\d{2}-\d{2}$', line):
                continue
            # Skip lines that are just numbers with no context
            if re.match(r'^[\d\.\,\-\s]+$', line) and len(line) < 20:
                continue
            cleaned_lines.append(line)

        text = "\n".join(cleaned_lines)

        # Collapse multiple blank lines
        text = re.sub(r'\n{3,}', '\n\n', text)

        return text.strip()

    # ----------------------------------------------------------------
    # STEP 2: Split clean text into overlapping chunks
    # ----------------------------------------------------------------
    def split_text(self, text: str) -> list[str]:
        """
        Recursive character splitting.
        Tries to split on paragraph breaks first, then sentences,
        then words — never cuts mid-word if possible.
        """
        # Separators tried in order — paragraph → line → sentence → word
        separators = ["\n\n", "\n", ". ", " ", ""]

        chunks = self._recursive_split(text, separators, CHUNK_SIZE, CHUNK_OVERLAP)

        # Filter out chunks that are too short to be useful
        chunks = [c.strip() for c in chunks if len(c.strip()) > 50]

        return chunks

    def _recursive_split(self, text: str, separators: list, chunk_size: int, overlap: int) -> list[str]:
        """
        Core recursive splitting logic.
        Tries each separator in order until chunks are small enough.
        """
        # Base case — text is already small enough
        if len(text) <= chunk_size:
            return [text]

        # Try each separator
        separator = separators[-1]  # default to character split
        for sep in separators:
            if sep in text:
                separator = sep
                break

        # Split on the chosen separator
        splits = text.split(separator)

        chunks = []
        current_chunk = ""

        for split in splits:
            # If adding this split keeps us under chunk_size, add it
            if len(current_chunk) + len(split) + len(separator) <= chunk_size:
                current_chunk += split + separator
            else:
                # Save current chunk if it has content
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())

                # If a single split is larger than chunk_size,
                # recursively split it further
                if len(split) > chunk_size:
                    sub_chunks = self._recursive_split(
                        split,
                        separators[1:] if len(separators) > 1 else [""],
                        chunk_size,
                        overlap
                    )
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    # Start new chunk with overlap from previous chunk
                    overlap_text = current_chunk[-overlap:] if current_chunk else ""
                    current_chunk = overlap_text + split + separator

        # Don't forget the last chunk
        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        return chunks

    # ----------------------------------------------------------------
    # STEP 3: Tag each chunk with metadata
    # ----------------------------------------------------------------
    def create_chunk_documents(self, chunks: list[str], metadata: dict) -> list[dict]:
        """
        Wraps each chunk with metadata so we know where it came from.
        This is critical for citations later — when Gemini answers a question,
        we can say exactly which filing the answer came from.

        Each document looks like:
        {
            "text": "Apple's revenue was $394 billion...",
            "metadata": {
                "ticker": "AAPL",
                "form": "10-K",
                "filing_date": "2024-11-01",
                "chunk_index": 0,
                "total_chunks": 142,
                "source": "AAPL/10-K/2024-11-01"
            }
        }
        """
        documents = []
        total = len(chunks)

        for i, chunk in enumerate(chunks):
            doc = {
                "text": chunk,
                "metadata": {
                    **metadata,
                    "chunk_index": i,
                    "total_chunks": total,
                    "source": f"{metadata['ticker']}/{metadata['form']}/{metadata['filing_date']}"
                }
            }
            documents.append(doc)

        return documents

    # ----------------------------------------------------------------
    # STEP 4: Process a single filing file
    # ----------------------------------------------------------------
    def process_file(self, filepath: str, metadata: dict) -> list[dict]:
        """
        Full pipeline for one file:
        raw HTML → clean text → chunks → tagged documents
        """
        logger.info(f"Processing: {filepath}")

        # Read raw file
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            raw_content = f.read()

        if not raw_content.strip():
            logger.warning(f"Empty file: {filepath}")
            return []

        # Clean HTML → plain text
        clean_text = self.clean_html(raw_content)
        logger.info(f"Cleaned text length: {len(clean_text)} characters")

        # Split into chunks
        chunks = self.split_text(clean_text)
        logger.info(f"Created {len(chunks)} chunks")

        # Tag with metadata
        documents = self.create_chunk_documents(chunks, metadata)

        return documents

    # ----------------------------------------------------------------
    # STEP 5: Process all downloaded filings
    # ----------------------------------------------------------------
    def process_all(self) -> list[dict]:
        """
        Walks through data/raw/ and processes every filing.
        Saves results to data/processed/chunks.json
        """
        all_documents = []

        # Walk through raw directory structure
        # data/raw/{TICKER}/{FORM}/{DATE}.htm
        for ticker_dir in sorted(self.raw_dir.iterdir()):
            if not ticker_dir.is_dir():
                continue

            ticker = ticker_dir.name

            for form_dir in sorted(ticker_dir.iterdir()):
                if not form_dir.is_dir():
                    continue

                form = form_dir.name

                # Get all .htm files (skip metadata JSONs)
                htm_files = sorted([
                    f for f in form_dir.iterdir()
                    if f.suffix in [".htm", ".html", ".txt"]
                    and "metadata" not in f.name
                ])

                for filepath in tqdm(htm_files, desc=f"{ticker}/{form}"):
                    # Load the metadata JSON that was saved alongside it
                    meta_file = filepath.parent / f"{filepath.stem}_metadata.json"

                    if meta_file.exists():
                        with open(meta_file) as f:
                            file_metadata = json.load(f)
                    else:
                        # Fallback metadata if JSON missing
                        file_metadata = {
                            "ticker": ticker,
                            "form": form,
                            "filing_date": filepath.stem,
                        }

                    # Process this file
                    documents = self.process_file(str(filepath), file_metadata)
                    all_documents.extend(documents)

                    logger.info(f"Total documents so far: {len(all_documents)}")

        # Save all chunks to disk
        output_path = self.processed_dir / "chunks.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(all_documents, f, indent=2, ensure_ascii=False)

        logger.success(f"Saved {len(all_documents)} chunks to {output_path}")
        return all_documents


if __name__ == "__main__":
    chunker = DocumentChunker()
    documents = chunker.process_all()

    # Print summary
    print("\n" + "="*40)
    print("CHUNKING COMPLETE")
    print("="*40)
    print(f"Total chunks: {len(documents)}")

    # Show breakdown by ticker and form
    from collections import Counter
    sources = [f"{d['metadata']['ticker']}/{d['metadata']['form']}" for d in documents]
    breakdown = Counter(sources)
    for source, count in sorted(breakdown.items()):
        print(f"  {source}: {count} chunks")

    # Show a sample chunk so you can verify quality
    if documents:
        print("\nSample chunk:")
        print("-"*40)
        sample = documents[50]
        print(f"Source: {sample['metadata']['source']}")
        print(f"Chunk {sample['metadata']['chunk_index']} of {sample['metadata']['total_chunks']}")
        print(f"Text preview: {sample['text'][:300]}...")