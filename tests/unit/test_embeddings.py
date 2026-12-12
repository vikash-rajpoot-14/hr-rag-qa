"""OpenAIEmbedder tests with a fake client: no network, no API cost."""

from types import SimpleNamespace

import pytest

from hr_rag.embeddings import openai_embedder
from hr_rag.embeddings.openai_embedder import OpenAIEmbedder


class FakeEmbeddings:
    """Mimics client.embeddings.create; vector = [len(text)] * dim."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def create(self, *, model: str, input: list[str], dimensions: int):
        self.calls.append(input)
        data = [
            SimpleNamespace(index=i, embedding=[float(len(t))] * dimensions)
            for i, t in enumerate(input)
        ]
        return SimpleNamespace(data=list(reversed(data)))  # out of order on purpose


@pytest.fixture
def fake() -> FakeEmbeddings:
    return FakeEmbeddings()


@pytest.fixture
def embedder(fake: FakeEmbeddings) -> OpenAIEmbedder:
    return OpenAIEmbedder(client=SimpleNamespace(embeddings=fake))


def test_batches_requests(embedder: OpenAIEmbedder, fake: FakeEmbeddings, monkeypatch) -> None:
    monkeypatch.setattr(openai_embedder, "BATCH_SIZE", 2)
    embedder.embed_documents(["a", "bb", "ccc", "dddd", "eeeee"])
    assert [len(c) for c in fake.calls] == [2, 2, 1]


def test_keeps_input_order(embedder: OpenAIEmbedder) -> None:
    vectors = embedder.embed_documents(["a", "bb", "ccc"])
    assert [v[0] for v in vectors] == [1.0, 2.0, 3.0]


def test_vectors_have_configured_dim(embedder: OpenAIEmbedder) -> None:
    assert len(embedder.embed_query("sick leave")) == embedder.dim


def test_rejects_empty_text(embedder: OpenAIEmbedder) -> None:
    with pytest.raises(ValueError):
        embedder.embed_documents(["ok", "   "])
