"""Wire the nodes into a LangGraph and run it.

Agentic RAG: retrieval is a tool the LLM calls. Compared with qa.py (one fixed
search with the user's exact words), the agent can rewrite the query into policy
language, search once per topic, and retry with other words when a search misses.
qa.py stays as the baseline: run the eval on both to see whether this is better.

Usage:
    uv run python -m hr_rag.graph.workflow "how many sick leaves do I get?"
    uv run python -m hr_rag.graph.workflow "..." --role hr
"""

import argparse
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from hr_rag.embeddings.base import Embedder
from hr_rag.embeddings.openai_embedder import OpenAIEmbedder
from hr_rag.graph.nodes import Nodes, ToolLLM
from hr_rag.graph.state import GraphState
from hr_rag.llm.client import complete_structured, complete_with_tools
from hr_rag.llm.prompts import AGENT_PROMPT
from hr_rag.llm.schemas import Answer
from hr_rag.observability.tracing import flush, observe, propagate_attributes, update_span
from hr_rag.qa import LLM
from hr_rag.retrieval.vectorstore import VectorStore


def build_graph(
    *,
    embedder: Embedder,
    store: VectorStore,
    tool_llm: ToolLLM = complete_with_tools,
    answer_llm: LLM = complete_structured,
) -> CompiledStateGraph:
    """Build once (at API startup) and reuse: the graph holds no per-request state."""
    nodes = Nodes(embedder=embedder, store=store, tool_llm=tool_llm, answer_llm=answer_llm)

    graph = StateGraph(GraphState)
    graph.add_node("agent", nodes.agent)
    graph.add_node("tools", nodes.tools)
    graph.add_node("generate", nodes.generate)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", nodes.route, {"tools": "tools", "generate": "generate"})
    graph.add_edge("tools", "agent")  # after searching, the agent decides again
    graph.add_edge("generate", END)
    return graph.compile()


def initial_state(question: str, role: str | None) -> dict[str, Any]:
    return {
        "question": question,
        "role": role,
        "messages": [
            {"role": "system", "content": AGENT_PROMPT},
            {"role": "user", "content": question},
        ],
        "hits": [],
        "searches": 0,
        "answer": None,
    }


# The root of the trace: agent LLM calls, each search and the final answer nest under it.
@observe(name="agent_answer", capture_input=False, capture_output=False)
def answer_with_agent(question: str, *, role: str | None, graph: CompiledStateGraph) -> Answer:
    final = graph.invoke(initial_state(question, role))
    answer: Answer = final["answer"]
    update_span(
        input={"question": question, "role": role},
        output=answer.model_dump(),
        metadata={"searches": final["searches"], "sources": len(final["hits"])},
    )
    return answer


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the agentic HR assistant a question.")
    parser.add_argument("question")
    parser.add_argument("--role", help="only search chunks this role may see")
    args = parser.parse_args()

    store = VectorStore()
    graph = build_graph(embedder=OpenAIEmbedder(), store=store)
    with propagate_attributes(tags=["cli", "agent"]):
        answer = answer_with_agent(args.question, role=args.role, graph=graph)
    store.client.close()
    flush()

    print(f"\n{answer.answer}\n")
    for c in answer.citations:
        where = " > ".join(p for p in (c.policy_name, c.section_path) if p)
        print(f"[{c.number}] {where} ({c.source_file}, score {c.score})")


if __name__ == "__main__":
    main()
