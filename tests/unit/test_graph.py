"""LangGraph agent tests: scripted fake agent LLM, fake answer LLM, in-memory Qdrant."""

import json

import pytest
from qdrant_client import QdrantClient

from hr_rag.graph import nodes
from hr_rag.graph.workflow import answer_with_agent, build_graph
from hr_rag.ingestion.models import Chunk, make_chunk_id
from hr_rag.llm.schemas import LLMAnswer
from hr_rag.qa import NOT_FOUND
from hr_rag.retrieval.vectorstore import VectorStore

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")

DIM = 1536


def unit(axis: int) -> list[float]:
    v = [0.0] * DIM
    v[axis] = 1.0
    return v


class KeywordEmbedder:
    """'sick' queries point along axis 0, everything else along axis 1."""

    dim = DIM

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return unit(0) if "sick" in text.lower() else unit(1)


def search(query: str, call_id: str = "c1") -> dict:
    """An assistant message that calls the search tool."""
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "search_hr_policies", "arguments": json.dumps({"query": query})},
            }
        ],
    }


DONE = {"role": "assistant", "content": "DONE"}


class ScriptedAgent:
    """Returns the given replies in order; repeats the last one when it runs out."""

    def __init__(self, *replies: dict) -> None:
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    def __call__(self, messages, tools):
        self.calls.append(list(messages))
        return self.replies[min(len(self.calls), len(self.replies)) - 1]


class FakeAnswerLLM:
    def __init__(self) -> None:
        self.calls: list[list[dict]] = []

    def __call__(self, messages, schema):
        self.calls.append(messages)
        return LLMAnswer(answerable=True, answer="6 days [1].", cited_sources=[1])


def chunk(source: str, i: int, text: str, roles: list[str]) -> Chunk:
    return Chunk(
        text=text,
        embed_text=text,
        policy_name=source.removesuffix(".docx"),
        section_path="",
        source_path=source,
        chunk_index=i,
        chunk_id=make_chunk_id(source, i),
        allowed_roles=roles,
    )


@pytest.fixture
def store() -> VectorStore:
    s = VectorStore(client=QdrantClient(location=":memory:"), collection="test")
    s.ensure_collection()
    s.upsert_chunks(
        [
            chunk("Leave Policy.docx", 0, "Sick leave: 6 days per year.", ["all"]),
            chunk("Travel Policy.docx", 0, "Travel is reimbursed within 30 days.", ["all"]),
            chunk("HR Handbook.docx", 0, "Salary bands for sick-leave cover staff.", ["hr"]),
        ],
        [unit(0), unit(1), unit(0)],
        doc_hash="h",
    )
    return s


def ask(store, agent, answer_llm=None, role="employee", question="How many sick leaves?"):
    answer_llm = answer_llm or FakeAnswerLLM()
    graph = build_graph(embedder=KeywordEmbedder(), store=store, tool_llm=agent, answer_llm=answer_llm)
    return answer_with_agent(question, role=role, graph=graph)


def test_searches_then_answers_with_citations(store: VectorStore) -> None:
    agent = ScriptedAgent(search("sick leave"), DONE)
    answer = ask(store, agent)
    assert answer.answer == "6 days [1]."
    assert [c.policy_name for c in answer.citations] == ["Leave Policy"]
    # The agent saw the search result as a tool message.
    tool_reply = agent.calls[1][-1]
    assert tool_reply["role"] == "tool" and "Sick leave: 6 days" in tool_reply["content"]


def test_role_comes_from_state_not_the_model(store: VectorStore) -> None:
    """An employee's search must never return HR-only chunks, whatever the model asks."""
    agent = ScriptedAgent(search("sick leave salary bands"), DONE)
    ask(store, agent, role="employee")
    assert "Salary bands" not in agent.calls[1][-1]["content"]


def test_hr_role_sees_hr_chunks(store: VectorStore) -> None:
    agent = ScriptedAgent(search("sick leave"), DONE)
    ask(store, agent, role="hr")
    assert "Salary bands" in agent.calls[1][-1]["content"]


def test_multiple_searches_collect_sources_from_each(store: VectorStore) -> None:
    agent = ScriptedAgent(search("sick leave", "c1"), search("travel reimbursement", "c2"), DONE)
    answer_llm = FakeAnswerLLM()
    ask(store, agent, answer_llm=answer_llm)
    prompt = answer_llm.calls[0][-1]["content"]
    assert "[1] Leave Policy" in prompt and "[2] Travel Policy" in prompt


def test_repeated_search_does_not_duplicate_sources(store: VectorStore) -> None:
    agent = ScriptedAgent(search("sick leave", "c1"), search("sick days", "c2"), DONE)
    answer_llm = FakeAnswerLLM()
    ask(store, agent, answer_llm=answer_llm)
    assert "[2]" not in answer_llm.calls[0][-1]["content"]
    assert "already found" in agent.calls[2][-1]["content"]


def test_search_limit_stops_a_looping_agent(store: VectorStore) -> None:
    agent = ScriptedAgent(search("sick leave"))  # never says DONE
    answer = ask(store, agent)
    assert len(agent.calls) == nodes.MAX_SEARCHES + 1  # the last call's request is not run
    assert answer.answer == "6 days [1]."  # still answers from what it found


def test_no_search_means_not_found_without_answer_llm(store: VectorStore) -> None:
    answer_llm = FakeAnswerLLM()
    answer = ask(store, ScriptedAgent(DONE), answer_llm=answer_llm)
    assert answer.answer == NOT_FOUND
    assert answer_llm.calls == []


def test_broken_tool_arguments_fall_back_to_question(store: VectorStore) -> None:
    broken = search("x")
    broken["tool_calls"][0]["function"]["arguments"] = "{not json"
    agent = ScriptedAgent(broken, DONE)
    ask(store, agent, question="How many sick leaves?")
    assert "Sick leave: 6 days" in agent.calls[1][-1]["content"]
