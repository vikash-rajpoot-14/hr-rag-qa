"""What flows through the graph. Each node reads the state and returns the keys it changes."""

import operator
from typing import Annotated, Any, TypedDict

from hr_rag.llm.schemas import Answer
from hr_rag.retrieval.vectorstore import SearchHit


class GraphState(TypedDict):
    question: str
    # Who is asking. Set from the authenticated user, read by the search tool.
    # The LLM never sees or sets it, so it can't search outside the user's access.
    role: str | None
    # The agent's conversation in OpenAI format (system, user, assistant, tool).
    # `operator.add` = a node's returned messages are APPENDED, not replacing the list.
    messages: Annotated[list[dict[str, Any]], operator.add]
    # Every unique chunk found so far, in the order found. Numbered [1]..[n] for citations.
    hits: list[SearchHit]
    searches: int  # how many searches ran; capped so the agent can't loop (and spend) forever
    answer: Answer | None  # set by the final node
