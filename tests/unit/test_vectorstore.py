"""VectorStore tests against Qdrant's in-memory mode: no server, no API calls."""

import pytest
from qdrant_client import QdrantClient

from hr_rag.ingestion.chunker import Chunk, make_chunk_id
from hr_rag.retrieval.vectorstore import VectorStore

# In-memory Qdrant ignores payload indexes and says so; that is expected here.
pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")


def make_chunks(source: str, n: int, roles: list[str] | None = None) -> list[Chunk]:
    return [
        Chunk(
            text=f"text {i}",
            embed_text=f"Policy\n\ntext {i}",
            policy_name="Policy",
            section_path="",
            source_path=source,
            chunk_index=i,
            chunk_id=make_chunk_id(source, i),
            allowed_roles=roles or ["all"],
        )
        for i in range(n)
    ]


def vec(store: VectorStore, hot: int) -> list[float]:
    """Unit vector pointing along axis `hot`: easy to predict search results."""
    v = [0.0] * store.dim
    v[hot] = 1.0
    return v


@pytest.fixture
def store() -> VectorStore:
    s = VectorStore(client=QdrantClient(location=":memory:"), collection="test")
    s.ensure_collection()
    return s


def test_ensure_collection_is_idempotent(store: VectorStore) -> None:
    store.ensure_collection()  # second call must not raise


def test_upsert_twice_does_not_duplicate(store: VectorStore) -> None:
    chunks = make_chunks("a.docx", 3)
    vectors = [vec(store, i) for i in range(3)]
    store.upsert_chunks(chunks, vectors, doc_hash="h1")
    store.upsert_chunks(chunks, vectors, doc_hash="h1")
    assert store.count() == 3


def test_stored_hash(store: VectorStore) -> None:
    assert store.stored_hash("a.docx") is None
    store.upsert_chunks(make_chunks("a.docx", 2), [vec(store, 0), vec(store, 1)], doc_hash="h1")
    assert store.stored_hash("a.docx") == "h1"


def test_delete_document_only_removes_that_document(store: VectorStore) -> None:
    store.upsert_chunks(make_chunks("a.docx", 2), [vec(store, 0), vec(store, 1)], "ha")
    store.upsert_chunks(make_chunks("b.docx", 1), [vec(store, 2)], "hb")
    store.delete_document("a.docx")
    assert store.stored_sources() == {"b.docx"}


def test_search_returns_closest_chunk(store: VectorStore) -> None:
    store.upsert_chunks(make_chunks("a.docx", 3), [vec(store, i) for i in range(3)], "h")
    hits = store.search(vec(store, 1), top_k=1)
    assert hits[0].chunk.chunk_index == 1
    assert hits[0].score == pytest.approx(1.0)


def test_search_filters_by_role(store: VectorStore) -> None:
    store.upsert_chunks(make_chunks("public.docx", 1, ["all"]), [vec(store, 0)], "h1")
    store.upsert_chunks(make_chunks("hr.docx", 1, ["hr"]), [vec(store, 0)], "h2")
    as_employee = {h.chunk.source_path for h in store.search(vec(store, 0), role="employee")}
    as_hr = {h.chunk.source_path for h in store.search(vec(store, 0), role="hr")}
    assert as_employee == {"public.docx"}
    assert as_hr == {"public.docx", "hr.docx"}


def test_mismatched_lengths_rejected(store: VectorStore) -> None:
    with pytest.raises(ValueError):
        store.upsert_chunks(make_chunks("a.docx", 2), [vec(store, 0)], "h")
