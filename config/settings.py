# config/settings.py

from dotenv import load_dotenv
import os

load_dotenv()

# --- Gemini ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# --- Embedding Model (free, runs locally, no API key needed) ---
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# --- Vector Store ---
CHROMA_PERSIST_DIR = "./data/embeddings/chromadb"
COLLECTION_NAME = "finsight_financial_docs"

# --- Chunking ---
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50
MAX_RETRIEVAL_CHUNKS = 5

# --- SEC EDGAR ---
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT")
SEC_BASE_URL = "https://data.sec.gov"
SEC_RATE_LIMIT_DELAY = 0.15  # seconds between requests

# Companies we want to analyze: ticker → CIK number
TARGET_COMPANIES = {
    "AAPL": "0000320193",
    "MSFT": "0000789019",
    "GOOGL": "0001652044",
    "AMZN": "0001018724",
    "META": "0001326801",
    "NVDA": "0001045810",
}

# Filing types to download
TARGET_FILINGS = ["10-K", "10-Q"]

# How many of each filing type per company
# 10-K: last 2 annual reports
# 10-Q: last 6 quarterly reports
MAX_FILINGS_PER_TYPE = 6

# --- Database (for SQL agent later) ---
DATABASE_URL = "sqlite:///./data/financials.db"

# --- Paths ---
DATA_RAW_DIR = "./data/raw"
DATA_PROCESSED_DIR = "./data/processed"
DATA_EMBEDDINGS_DIR = "./data/embeddings"

# --- App ---
LOG_LEVEL = "INFO"
APP_ENV = os.getenv("APP_ENV", "development")


## added at phase 2 ##

# --- Agent Settings ---
MAX_RETRIEVAL_CHUNKS = 5
SQL_RESULT_LIMIT = 10
AVAILABLE_COMPANIES = "Apple (AAPL) and Microsoft (MSFT)"