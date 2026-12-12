"""Pipeline logic tests: fake parser/chunker/embedder + in-memory Qdrant.

No docling, no OpenAI, no server. Each fake "document" is a text file whose
lines become chunks, so tests control exactly what gets ingested.
"""

from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from hr_rag.ingestion import pipeline
from hr_rag.ingestion.chunker import Chunk, make_chunk_id
from hr_rag.ingestion.pipeline import Status, run
from hr_rag.retrieval.vectorstore import VectorStore

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")


class FakeEmbedder:
    dim = 1536

    def __init__(self) -> None:
        self.texts_embedded = 0
        self.fail = False

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise RuntimeError("API down")
        self.texts_embedded += len(texts)
        return [[1.0] + [0.0] * (self.dim - 1) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def fake_parse(path: Path) -> Path:
    return path  # the fake chunker reads the file itself


def fake_chunk(path: Path) -> list[Chunk]:
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    return [
        Chunk(
            text=line,
            embed_text=line,
            policy_name=path.stem,
            section_path="",
            source_path=str(path),
            chunk_index=i,
            chunk_id=make_chunk_id(str(path), i),
            allowed_roles=["all"],
        )
        for i, line in enumerate(lines)
    ]


@pytest.fixture(autouse=True)
def fake_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline, "parse_document", fake_parse)
    monkeypatch.setattr(pipeline, "chunk_documents", fake_chunk)
    monkeypatch.setattr(pipeline, "SUPPORTED_SUFFIXES", {".docx"})


@pytest.fixture
def store() -> VectorStore:
    return VectorStore(client=QdrantClient(location=":memory:"), collection="test")


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


def write(docs: Path, name: str, *lines: str) -> Path:
    path = docs / name
    path.write_text("\n".join(lines))
    return path


def test_first_run_ingests_everything(tmp_path: Path, store: VectorStore, embedder: FakeEmbedder) -> None:
    write(tmp_path, "leave.docx", "a", "b", "c")
    write(tmp_path, "dress.docx", "d")
    report = run(tmp_path, store, embedder)
    assert report.count(Status.INGESTED) == 2
    assert store.count() == 4


def test_second_run_skips_unchanged(tmp_path: Path, store: VectorStore, embedder: FakeEmbedder) -> None:
    write(tmp_path, "leave.docx", "a", "b")
    run(tmp_path, store, embedder)
    embedded_before = embedder.texts_embedded

    report = run(tmp_path, store, embedder)
    assert report.count(Status.SKIPPED) == 1
    assert embedder.texts_embedded == embedded_before  # no paid API calls


def test_changed_file_replaces_all_old_chunks(tmp_path: Path, store: VectorStore, embedder: FakeEmbedder) -> None:
    path = write(tmp_path, "leave.docx", "a", "b", "c")
    run(tmp_path, store, embedder)
    write(tmp_path, "leave.docx", "only one line now")

    report = run(tmp_path, store, embedder)
    assert report.results[str(path)] == Status.INGESTED
    assert store.count() == 1  # chunks 1 and 2 from the old version are gone


def test_force_reingests_unchanged(tmp_path: Path, store: VectorStore, embedder: FakeEmbedder) -> None:
    write(tmp_path, "leave.docx", "a")
    run(tmp_path, store, embedder)
    report = run(tmp_path, store, embedder, force=True)
    assert report.count(Status.INGESTED) == 1


def test_deleted_file_is_removed(tmp_path: Path, store: VectorStore, embedder: FakeEmbedder) -> None:
    write(tmp_path, "leave.docx", "a")
    gone = write(tmp_path, "old.docx", "b", "c")
    run(tmp_path, store, embedder)
    gone.unlink()

    report = run(tmp_path, store, embedder)
    assert report.removed_sources == [str(gone)]
    assert store.count() == 1


def test_failure_keeps_old_chunks_and_other_files(tmp_path: Path, store: VectorStore, embedder: FakeEmbedder) -> None:
    write(tmp_path, "leave.docx", "a", "b")
    run(tmp_path, store, embedder)
    write(tmp_path, "leave.docx", "a", "b", "edited")  # changed -> needs re-embedding
    embedder.fail = True

    report = run(tmp_path, store, embedder)
    assert report.count(Status.FAILED) == 1
    assert store.count() == 2  # old version still searchable


def test_ignores_unsupported_and_lock_files(tmp_path: Path, store: VectorStore, embedder: FakeEmbedder) -> None:
    write(tmp_path, "leave.docx", "a")
    write(tmp_path, "notes.txt", "x")
    write(tmp_path, "~$leave.docx", "lock")
    report = run(tmp_path, store, embedder)
    assert list(report.results) == [str(tmp_path / "leave.docx")]
