"""The graph's nodes: agent (decide what to search), tools (run searches), generate (answer).

    START -> agent --tool call--> tools -> agent -> ... --DONE / limit--> generate -> END

Nodes are methods of one class so they share the clients (embedder, Qdrant, LLMs)
without globals; tests build it with fakes.
"""

import json
from collections.abc import Callable
from typing import Any, Literal

from hr_rag.embeddings.base import Embedder
from hr_rag.graph.state import GraphState
from hr_rag.llm.prompts import SEARCH_TOOL, format_tool_result
from hr_rag.qa import LLM, generate, retrieve
from hr_rag.retrieval.vectorstore import VectorStore

MAX_SEARCHES = 3  # per question: enough for a multi-policy question, bounds cost and latency
MAX_SOURCES = 8  # chunks sent to the final answer; more = a longer, pricier prompt

# Shape of the tool-calling LLM: (messages, tools) -> assistant message dict.
ToolLLM = Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]]


class Nodes:
    def __init__(self, *, embedder: Embedder, store: VectorStore, tool_llm: ToolLLM, answer_llm: LLM) -> None:
        self.embedder = embedder
        self.store = store
        self.tool_llm = tool_llm
        self.answer_llm = answer_llm

    # ---------- nodes ----------

    def agent(self, state: GraphState) -> dict[str, Any]:
        """Ask the LLM what to do next: call the search tool, or say DONE."""
        reply = self.tool_llm(state["messages"], [SEARCH_TOOL])
        return {"messages": [reply]}

    def tools(self, state: GraphState) -> dict[str, Any]:
        """Run every search the agent asked for and hand the results back to it."""
        hits = list(state["hits"])
        seen = {h.chunk.chunk_id for h in hits}
        searches = state["searches"]
        replies = []

        # The API requires one tool reply per tool call, even ones we refuse.
        for call in state["messages"][-1].get("tool_calls", []):
            if call["function"]["name"] != SEARCH_TOOL["function"]["name"]:
                content = "Unknown tool."
            elif searches >= MAX_SEARCHES:
                content = "Search limit reached. Reply DONE."
            else:
                searches += 1
                query = _query_from(call) or state["question"]
                # role comes from state (the user), not from the tool call (the model).
                found = retrieve(query, role=state["role"], embedder=self.embedder, store=self.store)
                room = MAX_SOURCES - len(hits)
                new = [h for h in found if h.chunk.chunk_id not in seen][: max(room, 0)]
                if found and not new:
                    content = "Nothing new: these results were already found earlier."
                else:
                    content = format_tool_result(new, first_number=len(hits) + 1)
                hits.extend(new)
                seen.update(h.chunk.chunk_id for h in new)
            replies.append({"role": "tool", "tool_call_id": call["id"], "content": content})

        return {"messages": replies, "hits": hits, "searches": searches}

    def generate(self, state: GraphState) -> dict[str, Any]:
        """Write the final answer from the collected sources only (the same code as qa.py)."""
        return {"answer": generate(state["question"], state["hits"], llm=self.answer_llm)}

    # ---------- routing ----------

    def route(self, state: GraphState) -> Literal["tools", "generate"]:
        """After the agent: search again, or stop and answer."""
        wants_tools = bool(state["messages"][-1].get("tool_calls"))
        if wants_tools and state["searches"] < MAX_SEARCHES and len(state["hits"]) < MAX_SOURCES:
            return "tools"
        return "generate"


def _query_from(call: dict[str, Any]) -> str:
    """The `query` argument of a tool call; '' if the model sent broken JSON."""
    try:
        return str(json.loads(call["function"]["arguments"]).get("query", "")).strip()
    except (json.JSONDecodeError, AttributeError):
        return ""
