"""Central configuration for CiteGraph RAG."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

# Resolve project root and load environment variables once at import time.
BASE_DIR: Path = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Model & retrieval constants
EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
CHUNK_SIZE: int = 800
CHUNK_OVERLAP: int = 150
TOP_K: int = 4

# Relative paths (kept as strings for portability and easy serialization)
VECTORSTORE_DIR: str = "vectorstore"
PROMPT_LIBRARY_PATH: str = "prompts/prompt_library.yaml"
SAMPLE_PDF_PATH: str = "data/sample_ai_notes.pdf"

# Resolved filesystem paths
VECTORSTORE_PATH: Path = BASE_DIR / VECTORSTORE_DIR
PROMPT_LIBRARY_FILE: Path = BASE_DIR / PROMPT_LIBRARY_PATH
SAMPLE_PDF_FILE: Path = BASE_DIR / SAMPLE_PDF_PATH

# Relevance threshold for FAISS squared L2 distance on L2-normalized embeddings.
# For normalized vectors: d^2 = 2 * (1 - cosine_similarity).
# A threshold of 1.35 corresponds to cosine similarity >= 0.325.
RELEVANCE_DISTANCE_THRESHOLD: float = 1.35

# LLM generation settings
LLM_TEMPERATURE: float = 0.1
LLM_MAX_RETRIES: int = 2

# Logging configuration
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()


def get_google_api_key() -> str | None:
    """Return the configured GOOGLE_API_KEY, reloading .env if updated."""
    env_file = BASE_DIR / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=True)
    key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not key or key == "your_key_here":
        return None
    return key


def configure_logging(level: str | None = None) -> logging.Logger:
    """Configure structured root logging once and return the package logger."""
    resolved_level = (level or LOG_LEVEL).upper()
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=resolved_level,
            format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    else:
        root_logger.setLevel(resolved_level)
    return logging.getLogger("citegraph_rag")
