"""Basic RAG question answering: embed -> search -> LLM answer with citations.

This is the simple, linear version. The LangGraph flow (query rewrite, grading,
fallback) will replace it later; keep this one as the baseline to compare against.

Flow:  answer_question = retrieve (embed + vector search) -> generate (LLM)
retrieve() and generate() are separate so the eval can inspect the retrieved
chunks between the two steps.

Usage:
    uv run python -m hr_rag.qa "how many sick leaves do I get?"
    uv run python -m hr_rag.qa "..." --role hr --sources
"""

import argparse
from collections.abc import Callable
from pathlib import Path

from hr_rag.config import get_settings
from hr_rag.embeddings.base import Embedder
from hr_rag.embeddings.openai_embedder import OpenAIEmbedder
from hr_rag.llm.client import complete_structured
from hr_rag.llm.prompts import build_messages
from hr_rag.llm.schemas import Answer, Citation, LLMAnswer
from hr_rag.observability.tracing import flush, observe, propagate_attributes, update_span
from hr_rag.retrieval.vectorstore import SearchHit, VectorStore

# Below this cosine score nothing retrieved is about the question, so we answer
# "not found" without paying for an LLM call. Tune it with the eval set later.
MIN_SCORE = 0.15

NOT_FOUND = "I couldn't find this in the HR policies. Please contact HR for help."

# The shape of an LLM function: (messages, schema) -> parsed answer. Tests pass
# a fake with this shape instead of calling a real model.
LLM = Callable[[list[dict[str, str]], type[LLMAnswer]], LLMAnswer]


def to_citation(number: int, hit: SearchHit) -> Citation:
    """Build a citation from our own chunk metadata, never from LLM text, so it can't be faked."""
    chunk = hit.chunk
    return Citation(
        number=number,
        policy_name=chunk.policy_name,
        section_path=chunk.section_path,
        source_file=Path(chunk.source_path).name,
        effective_date=chunk.effective_date,
        snippet=chunk.text[:300],
        score=round(hit.score, 3),
    )


# capture_input=False: the args include the embedder/store objects; we log what matters by hand.
@observe(name="retrieve", as_type="retriever", capture_input=False, capture_output=False)
def retrieve(
    question: str,
    *,
    role: str | None = None,
    top_k: int | None = None,
    embedder: Embedder | None = None,
    store: VectorStore | None = None,
) -> list[SearchHit]:
    """Top-k chunks for the question, dropping ones too dissimilar to be about it."""
    # Defaults for the CLI; the API and eval pass their shared clients in.
    embedder = embedder or OpenAIEmbedder()
    store = store or VectorStore()
    top_k = top_k or get_settings().top_k

    # Question -> vector -> the top_k most similar chunks this role may see.
    hits = store.search(embedder.embed_query(question), top_k=top_k, role=role)
    kept = [h for h in hits if h.score >= MIN_SCORE]
    # Tracing: log every hit (even dropped ones) so a bad answer can be traced
    # back to "the right chunk was never retrieved" vs "the LLM ignored it".
    update_span(
        input={"question": question, "top_k": top_k, "role": role},
        output=[
            {
                "policy": h.chunk.policy_name,
                "section": h.chunk.section_path,
                "score": round(h.score, 3),
                "text": h.chunk.text[:300],
            }
            for h in hits
        ],
        metadata={"returned": len(hits), "kept": len(kept), "min_score": MIN_SCORE},
    )
    return kept


@observe(name="answer_question", capture_input=False, capture_output=False)
def answer_question(
    question: str,
    *,
    role: str | None = None,
    top_k: int | None = None,
    embedder: Embedder | None = None,
    store: VectorStore | None = None,
    llm: LLM = complete_structured,
) -> Answer:
    """Full pipeline for one question. Its trace is the root that retrieve/generate nest under."""
    hits = retrieve(question, role=role, top_k=top_k, embedder=embedder, store=store)
    answer = generate(question, hits, llm=llm)
    update_span(input={"question": question, "role": role}, output=answer.model_dump())
    return answer


@observe(name="generate", capture_input=False, capture_output=False)
def generate(question: str, hits: list[SearchHit], *, llm: LLM = complete_structured) -> Answer:
    """Answer from the retrieved chunks only; 'not found' when there are none."""
    if not hits:
        update_span(output="no chunks above MIN_SCORE: answered NOT_FOUND without an LLM call")
        return Answer(question=question, answer=NOT_FOUND, answerable=False, citations=[])

    # Sources are numbered [1]..[n] in the prompt; the model answers and lists
    # which numbers it used, as structured JSON (LLMAnswer).
    result = llm(build_messages(question, hits), LLMAnswer)

    # Keep only source numbers that exist: the model may cite [7] when we sent 5.
    cited = sorted({n for n in result.cited_sources if 1 <= n <= len(hits)})
    citations = [to_citation(n, hits[n - 1]) for n in cited] if result.answerable else []
    return Answer(
        question=question,
        answer=result.answer,
        answerable=result.answerable,
        citations=citations,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the HR policy assistant a question.")
    parser.add_argument("question")
    parser.add_argument("--role", help="only use chunks this role may see")
    parser.add_argument("--sources", action="store_true", help="also print the cited text")
    args = parser.parse_args()

    store = VectorStore()
    # Tag CLI traces so they can be told apart from API and eval traffic in Langfuse.
    with propagate_attributes(tags=["cli"]):
        answer = answer_question(args.question, role=args.role, store=store)
    store.client.close()
    flush()  # short-lived script: send traces before exiting

    print(f"\n{answer.answer}\n")
    for c in answer.citations:
        where = " > ".join(p for p in (c.policy_name, c.section_path) if p)
        date = f", effective {c.effective_date}" if c.effective_date else ""
        print(f"[{c.number}] {where} ({c.source_file}{date}, score {c.score})")
        if args.sources:
            print(f"    {c.snippet!r}\n")


if __name__ == "__main__":
    main()
