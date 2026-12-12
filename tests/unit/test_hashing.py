from pathlib import Path

import pytest

from hr_rag.ingestion import hashing
from hr_rag.ingestion.hashing import file_hash


def write(path: Path, content: bytes) -> Path:
    path.write_bytes(content)
    return path


def test_same_content_gives_same_hash(tmp_path: Path) -> None:
    f = write(tmp_path / "a.docx", b"leave policy v1")
    assert file_hash(f) == file_hash(f)


def test_changed_content_changes_hash(tmp_path: Path) -> None:
    a = write(tmp_path / "a.docx", b"leave policy v1")
    b = write(tmp_path / "b.docx", b"leave policy v2")
    assert file_hash(a) != file_hash(b)


def test_hash_ignores_file_name(tmp_path: Path) -> None:
    a = write(tmp_path / "a.docx", b"same bytes")
    b = write(tmp_path / "renamed.docx", b"same bytes")
    assert file_hash(a) == file_hash(b)


def test_pipeline_version_changes_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = write(tmp_path / "a.docx", b"leave policy")
    before = file_hash(f)
    monkeypatch.setattr(hashing, "PIPELINE_VERSION", "v2")
    assert file_hash(f) != before


def test_large_file_is_hashed_fully(tmp_path: Path) -> None:
    """A change after the first read block must still change the hash."""
    size = hashing._BLOCK_SIZE * 3
    a = write(tmp_path / "a.docx", b"x" * size)
    b = write(tmp_path / "b.docx", b"x" * (size - 1) + b"y")
    assert file_hash(a) != file_hash(b)
