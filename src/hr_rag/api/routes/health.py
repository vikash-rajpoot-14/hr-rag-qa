"""GET /health: is the API up, and can it reach Qdrant?"""

from fastapi import APIRouter, Depends

from hr_rag.api.deps import get_store
from hr_rag.retrieval.vectorstore import VectorStore

router = APIRouter()


@router.get("/health")
def health(store: VectorStore = Depends(get_store)) -> dict[str, object]:
    try:
        # A cheap real query: proves Qdrant answers, and 0 chunks means "not ingested yet".
        chunks = store.count()
    except Exception:
        # Still return 200: the API itself is up, only its dependency is not.
        return {"status": "degraded", "qdrant": "unreachable"}
    return {"status": "ok", "chunks": chunks}
