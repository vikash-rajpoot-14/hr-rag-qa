"""Qdrant storage for chunks: create the collection, write, delete, search.

Each point is one chunk: id = chunk_id, vector = embedding of embed_text,
payload = the chunk's fields plus doc_hash (the file fingerprint from hashing.py,
used to skip unchanged documents on the next ingest).
"""

from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from hr_rag.config import get_settings
from hr_rag.ingestion.chunker import Chunk

# Payload fields we filter on. Qdrant filters work without indexes, but
# indexes keep them fast as the collection grows.
_INDEXED_FIELDS = ("source_path", "policy_name", "allowed_roles")


class SearchHit(BaseModel):
    chunk: Chunk
    score: float  # cosine similarity: higher = closer in meaning


class VectorStore:
    def __init__(self, client: QdrantClient | None = None, collection: str | None = None) -> None:
        settings = get_settings()
        self.client = client or QdrantClient(url=settings.qdrant_url)
        self.collection = collection or settings.qdrant_collection
        self.dim = settings.embedding_dim

    # ---------- setup ----------

    def ensure_collection(self) -> None:
        """Create the collection and payload indexes if missing. Safe to call every run."""
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
            )
        for field in _INDEXED_FIELDS:  # creating an existing index is a no-op
            self.client.create_payload_index(self.collection, field, PayloadSchemaType.KEYWORD)

    # ---------- write ----------

    def upsert_chunks(self, chunks: list[Chunk], vectors: list[list[float]], doc_hash: str) -> None:
        """Insert or overwrite chunks. Same chunk_id = overwrite, so reruns don't duplicate."""
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        points = [
            PointStruct(
                id=chunk.chunk_id,
                vector=vector,
                payload={**chunk.model_dump(), "doc_hash": doc_hash},
            )
            for chunk, vector in zip(chunks, vectors)
        ]
        self.client.upsert(self.collection, points=points, wait=True)

    def delete_document(self, source_path: str) -> None:
        """Remove every chunk of one document.

        Needed before re-ingesting a changed file: if it used to have 9 chunks
        and now has 7, upserting alone would leave chunks 7 and 8 behind.
        """
        self.client.delete(
            self.collection,
            points_selector=FilterSelector(filter=_match("source_path", source_path)),
            wait=True,
        )

    # ---------- read ----------

    def stored_hash(self, source_path: str) -> str | None:
        """doc_hash of this document's chunks, or None if it was never ingested."""
        points, _next_page = self.client.scroll(
            self.collection,
            scroll_filter=_match("source_path", source_path),
            limit=1,
            with_payload=["doc_hash"],
            with_vectors=False,
        )
        return points[0].payload.get("doc_hash") if points else None

    def stored_sources(self) -> set[str]:
        """Every source_path in the collection; used to find deleted files."""
        sources: set[str] = set()
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection,
                limit=256,
                offset=offset,
                with_payload=["source_path"],
                with_vectors=False,
            )
            sources.update(p.payload["source_path"] for p in points)
            if offset is None:
                return sources

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def search(self, query_vector: list[float], top_k: int = 5, role: str | None = None) -> list[SearchHit]:
        """Nearest chunks to the query vector, optionally limited to what `role` may see."""
        query_filter = None
        if role is not None:
            query_filter = Filter(
                must=[FieldCondition(key="allowed_roles", match=MatchAny(any=[role, "all"]))]
            )
        response = self.client.query_points(
            self.collection,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )
        return [
            SearchHit(chunk=Chunk.model_validate(p.payload), score=p.score)
            for p in response.points
        ]


def _match(key: str, value: str) -> Filter:
    return Filter(must=[FieldCondition(key=key, match=MatchValue(value=value))])


if __name__ == "__main__":
    store = VectorStore()
    store.ensure_collection()
    print(f"collection={store.collection!r} points={store.count()}")
    for source in sorted(store.stored_sources()):
        print(f"  {store.stored_hash(source)[:16]}  {source}")
    store.client.close()
