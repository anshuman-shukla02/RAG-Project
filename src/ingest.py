"""PDF ingestion, recursive chunking, and persistent FAISS vector store builder."""

from __future__ import annotations

import argparse
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    VECTORSTORE_PATH,
    configure_logging,
)

logger = configure_logging()


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load and cache local HuggingFace sentence embeddings (CPU / Apple Silicon)."""
    logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_pdfs(pdf_paths: Sequence[str | Path]) -> list[Document]:
    """Extract text page-by-page from PDFs while preserving source and 1-indexed page metadata."""
    documents: list[Document] = []
    for raw_path in pdf_paths:
        path = Path(raw_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Unsupported file type (expected .pdf): {path.name}")

        reader = PdfReader(str(path))
        page_count = 0
        for page_idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": path.name, "page": page_idx},
                )
            )
            page_count += 1

        logger.info("Loaded %d non-empty page(s) from %s", page_count, path.name)

    if not documents:
        raise ValueError("No extractable text found in the provided PDF file(s).")
    return documents


def split_documents(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Split documents into overlapping chunks while retaining page and source metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    logger.info(
        "Split %d page(s) into %d chunk(s) (size=%d, overlap=%d)",
        len(documents),
        len(chunks),
        chunk_size,
        chunk_overlap,
    )
    return chunks


def build_vectorstore(
    pdf_paths: Sequence[str | Path],
    vectorstore_dir: str | Path | None = None,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> dict[str, Any]:
    """Ingest PDF(s), compute embeddings, persist a FAISS index, and return stats."""
    start = time.perf_counter()
    target_dir = Path(vectorstore_dir) if vectorstore_dir else VECTORSTORE_PATH
    target_dir.mkdir(parents=True, exist_ok=True)

    documents = load_pdfs(pdf_paths)
    chunks = split_documents(
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(str(target_dir))

    elapsed = round(time.perf_counter() - start, 2)
    stats: dict[str, Any] = {
        "total_files": len(pdf_paths),
        "total_pages": len(documents),
        "total_chunks": len(chunks),
        "elapsed_seconds": elapsed,
        "vectorstore_dir": str(target_dir),
    }
    logger.info(
        "Indexing complete | files=%d | pages=%d | chunks=%d | time=%.2fs | dir=%s",
        stats["total_files"],
        stats["total_pages"],
        stats["total_chunks"],
        stats["elapsed_seconds"],
        stats["vectorstore_dir"],
    )
    return stats


def vectorstore_exists(vectorstore_dir: str | Path | None = None) -> bool:
    """Return True if a persisted FAISS index exists on disk."""
    target_dir = Path(vectorstore_dir) if vectorstore_dir else VECTORSTORE_PATH
    return (target_dir / "index.faiss").exists() and (target_dir / "index.pkl").exists()


def load_vectorstore(vectorstore_dir: str | Path | None = None) -> FAISS:
    """Load a persisted FAISS index from disk."""
    target_dir = Path(vectorstore_dir) if vectorstore_dir else VECTORSTORE_PATH
    if not vectorstore_exists(target_dir):
        raise FileNotFoundError(
            f"FAISS vector store not found at {target_dir}. "
            "Run 'python -m src.ingest --path data/sample_ai_notes.pdf' first."
        )
    embeddings = get_embeddings()
    return FAISS.load_local(
        str(target_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest PDF files into a local persistent FAISS index."
    )
    parser.add_argument(
        "--path",
        nargs="+",
        required=True,
        help="One or more PDF file paths to index.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional directory to store the FAISS index (defaults to vectorstore/).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for building the FAISS vector index."""
    args = _parse_args()
    stats = build_vectorstore(pdf_paths=args.path, vectorstore_dir=args.output_dir)
    print(
        f"Indexed {stats['total_files']} file(s), "
        f"{stats['total_pages']} page(s), "
        f"{stats['total_chunks']} chunk(s) "
        f"in {stats['elapsed_seconds']:.2f}s -> {stats['vectorstore_dir']}"
    )


if __name__ == "__main__":
    main()
