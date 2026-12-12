from openai import OpenAI

from hr_rag.config import get_settings

BATCH_SIZE = 100  # texts per API call: ~110 chunks -> 2 calls instead of 110


class OpenAIEmbedder:
    """Embedder backed by OpenAI's embeddings API (text-embedding-3-small by default)."""

    def __init__(self, client: OpenAI | None = None) -> None:
        settings = get_settings()
        self.model = settings.embedding_model
        self.dim = settings.embedding_dim
        # The client already retries rate limits and transient errors with backoff.
        self._client = client or OpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
            max_retries=5,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if any(not t.strip() for t in texts):
            raise ValueError("cannot embed empty text")

        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            response = self._client.embeddings.create(
                model=self.model,
                input=batch,
                # Ask for exactly the size Qdrant expects, so a model/dim mismatch
                # in config fails here instead of at upsert time.
                dimensions=self.dim,
            )
            # Sort by index to be safe; the API returns them in input order anyway.
            vectors.extend(d.embedding for d in sorted(response.data, key=lambda d: d.index))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


if __name__ == "__main__":
    embedder = OpenAIEmbedder()
    texts = [
        "how many sick leaves do I get",
        "sick leave entitlement is 6 days per year",
        "dress code on Fridays",
    ]
    query, *others = embedder.embed_documents(texts)
    print(f"model={embedder.model} dim={len(query)}")
    for text, vec in zip(texts[1:], others):
        # OpenAI vectors are normalized, so the dot product is the cosine similarity.
        similarity = sum(a * b for a, b in zip(query, vec))
        print(f"{similarity:.3f}  {texts[0]!r} vs {text!r}")
