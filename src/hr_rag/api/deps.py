"""Shared clients, created once at startup and reused by every request.

Routes ask for them with `Depends(get_store)` instead of creating their own.
Tests can then swap in fakes with `app.dependency_overrides[get_store] = ...`.
"""

from fastapi import Request
from langgraph.graph.state import CompiledStateGraph

from hr_rag.embeddings.openai_embedder import OpenAIEmbedder
from hr_rag.retrieval.vectorstore import VectorStore


def get_store(request: Request) -> VectorStore:
    # Set in api/main.py's lifespan at startup.
    return request.app.state.store


def get_embedder(request: Request) -> OpenAIEmbedder:
    return request.app.state.embedder


def get_graph(request: Request) -> CompiledStateGraph:
    return request.app.state.graph
