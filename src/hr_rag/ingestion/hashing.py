"""Fingerprint source files so ingestion can skip ones that haven't changed.

The hash covers the raw file bytes plus PIPELINE_VERSION and the embedding
model. Bump PIPELINE_VERSION whenever parsing or chunking changes, so every
document gets re-ingested even though the files themselves did not change.
"""

import hashlib
from pathlib import Path

from hr_rag.config import get_settings

PIPELINE_VERSION = "v1"

_BLOCK_SIZE = 64 * 1024  # read in 64 KB blocks so large files don't fill memory


def file_hash(path: Path) -> str:
    """SHA-256 of the pipeline version, the embedding model and the file's bytes."""
    digest = hashlib.sha256()
    digest.update(f"{PIPELINE_VERSION}|{get_settings().embedding_model}|".encode())
    with open(path, "rb") as f:  # binary: .docx files are zip archives, not text
        for block in iter(lambda: f.read(_BLOCK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


if __name__ == "__main__":
    settings = get_settings()
    for path in sorted(settings.docs_dir.glob("*.docx")):
        print(f"{file_hash(path)[:16]}  {path.name}")
