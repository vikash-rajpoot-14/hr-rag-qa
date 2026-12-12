"""Q&A logic tests: fake embedder, in-memory Qdrant, fake LLM. No API calls."""

import pytest
from qdrant_client import QdrantClient

from hr_rag.ingestion.chunker import Chunk, make_chunk_id
from hr_rag.llm.schemas import LLMAnswer
from hr_rag.qa import NOT_FOUND, answer_question
from hr_rag.retrieval.vectorstore import VectorStore

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")

DIM = 1536


def unit(axis: int) -> list[float]:
    v = [0.0] * DIM
    v[axis] = 1.0
    return v


class FakeEmbedder:
    """Every query points along axis 0, so it matches chunks stored on axis 0."""

    dim = DIM

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [unit(0) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return unit(0)


class FakeLLM:
    def __init__(self, reply: LLMAnswer) -> None:
        self.reply = reply
        self.calls: list[list[dict[str, str]]] = []

    def __call__(self, messages, schema):
        self.calls.append(messages)
        return self.reply


def chunk(i: int, text: str) -> Chunk:
    return Chunk(
        text=text,
        embed_text=text,
        policy_name="Leave Policy",
        section_path="Paid Leaves",
        source_path="HR docs/Leave Policy.docx",
        chunk_index=i,
        chunk_id=make_chunk_id("HR docs/Leave Policy.docx", i),
        allowed_roles=["all"],
        effective_date="2024-04-01",
    )


@pytest.fixture
def store() -> VectorStore:
    s = VectorStore(client=QdrantClient(location=":memory:"), collection="test")
    s.ensure_collection()
    s.upsert_chunks(
        [chunk(0, "Sick leave: 6 days per year."), chunk(1, "Casual leave: 6 days.")],
        [unit(0), unit(0)],
        doc_hash="h",
    )
    return s


def ask(store: VectorStore, llm: FakeLLM, **kwargs):
    return answer_question("sick leave?", embedder=FakeEmbedder(), store=store, llm=llm, **kwargs)


def test_answer_with_citations(store: VectorStore) -> None:
    llm = FakeLLM(LLMAnswer(answerable=True, answer="6 days [1].", cited_sources=[1]))
    result = ask(store, llm)
    assert result.answer == "6 days [1]."
    assert len(result.citations) == 1
    citation = result.citations[0]
    assert citation.source_file == "Leave Policy.docx"
    assert citation.effective_date == "2024-04-01"


def test_sources_are_numbered_in_prompt(store: VectorStore) -> None:
    llm = FakeLLM(LLMAnswer(answerable=True, answer="x", cited_sources=[]))
    ask(store, llm)
    prompt = llm.calls[0][-1]["content"]
    assert "[1] Leave Policy > Paid Leaves (effective 2024-04-01)" in prompt
    assert "[2]" in prompt


def test_invalid_citation_numbers_dropped(store: VectorStore) -> None:
    llm = FakeLLM(LLMAnswer(answerable=True, answer="x", cited_sources=[2, 2, 9, 0]))
    result = ask(store, llm)
    assert [c.number for c in result.citations] == [2]


def test_unanswerable_has_no_citations(store: VectorStore) -> None:
    llm = FakeLLM(LLMAnswer(answerable=False, answer="Not covered.", cited_sources=[1]))
    result = ask(store, llm)
    assert result.answerable is False
    assert result.citations == []


def test_nothing_relevant_skips_llm(store: VectorStore) -> None:
    store.delete_document("HR docs/Leave Policy.docx")
    llm = FakeLLM(LLMAnswer(answerable=True, answer="x", cited_sources=[]))
    result = ask(store, llm)
    assert result.answer == NOT_FOUND
    assert llm.calls == []  # no paid LLM call when nothing was retrieved
