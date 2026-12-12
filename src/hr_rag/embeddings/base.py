from typing import Protocol


class Embedder(Protocol):
    """Anything that turns text into vectors.

    The pipeline and retrieval code depend on this, not on a specific provider,
    so swapping OpenAI for a local model (e.g. bge-m3) is a one-line change.
    Documents and queries have separate methods because some models embed them
    differently (OpenAI doesn't, bge/E5/Cohere do).
    """

    dim: int  # vector size; Qdrant needs it to create the collection

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed many texts at ingestion time. Output order matches input order."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed one user question at search time."""
        ...
