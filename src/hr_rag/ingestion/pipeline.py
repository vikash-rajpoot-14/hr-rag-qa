"""Ingest HR documents into Qdrant: hash -> parse -> chunk -> embed -> store.

Re-running is cheap and safe:
- unchanged files are skipped (their stored doc_hash matches),
- changed files have all their old chunks replaced,
- files removed from the docs folder have their chunks deleted.

Usage:
    uv run python -m hr_rag.ingestion.pipeline            # ingest new/changed docs
    uv run python -m hr_rag.ingestion.pipeline --force    # re-ingest everything
"""

import argparse
import logging
import time
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field

from hr_rag.config import get_settings
from hr_rag.embeddings.base import Embedder
from hr_rag.embeddings.openai_embedder import OpenAIEmbedder
from hr_rag.ingestion.chunker import chunk_documents
from hr_rag.ingestion.hashing import file_hash
from hr_rag.ingestion.parser import parse_document
from hr_rag.retrieval.vectorstore import VectorStore

log = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".docx", ".pdf"}


class Status(StrEnum):
    INGESTED = "ingested"  # new or changed file, chunks written
    SKIPPED = "skipped"  # unchanged since the last run
    EMPTY = "empty"  # parsed but produced no chunks
    FAILED = "failed"  # error; old chunks (if any) were left untouched


class IngestReport(BaseModel):
    results: dict[str, Status] = Field(default_factory=dict)
    chunks_written: int = 0
    removed_sources: list[str] = Field(default_factory=list)

    def count(self, status: Status) -> int:
        return sum(1 for s in self.results.values() if s == status)


def find_documents(docs_dir: Path) -> list[Path]:
    """Supported files in docs_dir, sorted for stable runs. Skips Word lock files (~$...)."""
    return sorted(
        p
        for p in docs_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES and not p.name.startswith("~$")
    )


def ingest_file(path: Path, store: VectorStore, embedder: Embedder, force: bool = False) -> tuple[Status, int]:
    """Ingest one file. Returns (status, number of chunks written)."""
    source = str(path)
    doc_hash = file_hash(path)
    if not force and store.stored_hash(source) == doc_hash:
        return Status.SKIPPED, 0

    chunks = chunk_documents(parse_document(path))
    if not chunks:
        store.delete_document(source)  # the file may have had content before
        return Status.EMPTY, 0

    # Embed BEFORE deleting: if the API call fails, the old chunks stay searchable.
    vectors = embedder.embed_documents([c.embed_text for c in chunks])
    store.delete_document(source)  # drop stale chunks (e.g. old doc had more chunks)
    store.upsert_chunks(chunks, vectors, doc_hash)
    return Status.INGESTED, len(chunks)


def run(
    docs_dir: Path | None = None,
    store: VectorStore | None = None,
    embedder: Embedder | None = None,
    force: bool = False,
) -> IngestReport:
    """Ingest every document in docs_dir and remove chunks of deleted files."""
    docs_dir = docs_dir or get_settings().docs_dir
    store = store or VectorStore()
    embedder = embedder or OpenAIEmbedder()
    store.ensure_collection()

    report = IngestReport()
    paths = find_documents(docs_dir)
    log.info("found %d documents in %s", len(paths), docs_dir)

    for path in paths:
        started = time.perf_counter()
        try:
            status, n_chunks = ingest_file(path, store, embedder, force=force)
        except Exception:
            # One bad file must not stop the others; the traceback goes to the log.
            log.exception("failed: %s", path.name)
            status, n_chunks = Status.FAILED, 0
        report.results[str(path)] = status
        report.chunks_written += n_chunks
        log.info("%-8s %3d chunks %5.1fs  %s", status, n_chunks, time.perf_counter() - started, path.name)

    # Files that were ingested before but are gone from the folder now.
    on_disk = {str(p) for p in paths}
    for source in sorted(store.stored_sources() - on_disk):
        store.delete_document(source)
        report.removed_sources.append(source)
        log.info("removed  chunks of deleted file %s", source)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest HR documents into Qdrant.")
    parser.add_argument("--force", action="store_true", help="re-ingest even unchanged files")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # docling and httpx are chatty at INFO; keep the output to our own lines.
    for noisy in ("docling", "httpx", "RapidOCR"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    store = VectorStore()
    report = run(store=store, force=args.force)
    log.info(
        "\ndone: %d ingested, %d skipped, %d empty, %d failed, %d chunks written, "
        "%d deleted files cleaned up. Collection now holds %d chunks.",
        report.count(Status.INGESTED),
        report.count(Status.SKIPPED),
        report.count(Status.EMPTY),
        report.count(Status.FAILED),
        report.chunks_written,
        len(report.removed_sources),
        store.count(),
    )
    store.client.close()
    if report.count(Status.FAILED):
        raise SystemExit(1)  # non-zero exit so scripts/CI notice failures


if __name__ == "__main__":
    main()
