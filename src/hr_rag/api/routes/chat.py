"""POST /chat: answer one question from the HR policies."""

from fastapi import APIRouter, Depends
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from hr_rag.api.deps import get_graph
from hr_rag.graph.workflow import answer_with_agent
from hr_rag.llm.schemas import Answer
from hr_rag.observability.tracing import propagate_attributes

router = APIRouter()


class ChatRequest(BaseModel):
    """Request body. FastAPI rejects anything invalid with a 422 before our code runs."""

    question: str = Field(min_length=2, max_length=1000)  # cap length: long input = cost
    role: str | None = None  # only search chunks this role may see (None = everyone's)
    # Groups the questions of one chat window into a Langfuse session.
    session_id: str | None = Field(default=None, max_length=100)


# A plain `def` (not async): the agent blocks on network calls, so FastAPI
# runs it in a worker thread instead of stalling the event loop.
@router.post("/chat", response_model=Answer)
def chat(
    request: ChatRequest,
    graph: CompiledStateGraph = Depends(get_graph),
) -> Answer:
    # Everything traced inside this block gets the session id, the "api" tag and
    # the role, so in Langfuse you can filter web traffic or replay one chat.
    with propagate_attributes(
        session_id=request.session_id,
        tags=["api", "agent"],
        metadata={"role": request.role or "all"},
    ):
        # TODO(security): role must come from the authenticated user, not the body.
        return answer_with_agent(request.question.strip(), role=request.role, graph=graph)
