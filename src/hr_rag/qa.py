"""Basic RAG question answering: embed -> search -> LLM answer with citations.

This is the simple, linear version. The LangGraph flow (query rewrite, grading,
fallback) will replace it later; keep this one as the baseline to compare against.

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
from hr_rag.retrieval.vectorstore import SearchHit, VectorStore

# Below this cosine score nothing retrieved is about the question, so we answer
# "not found" without paying for an LLM call. Tune it with the eval set later.
MIN_SCORE = 0.15

NOT_FOUND = "I couldn't find this in the HR policies. Please contact HR for help."

LLM = Callable[[list[dict[str, str]], type[LLMAnswer]], LLMAnswer]


def to_citation(number: int, hit: SearchHit) -> Citation:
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


def answer_question(
    question: str,
    *,
    role: str | None = None,
    top_k: int | None = None,
    embedder: Embedder | None = None,
    store: VectorStore | None = None,
    llm: LLM = complete_structured,
) -> Answer:
    embedder = embedder or OpenAIEmbedder()
    store = store or VectorStore()
    top_k = top_k or get_settings().top_k

    hits = store.search(embedder.embed_query(question), top_k=top_k, role=role)
    hits = [h for h in hits if h.score >= MIN_SCORE]
    if not hits:
        return Answer(question=question, answer=NOT_FOUND, answerable=False, citations=[])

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
    answer = answer_question(args.question, role=args.role, store=store)
    store.client.close()

    print(f"\n{answer.answer}\n")
    for c in answer.citations:
        where = " > ".join(p for p in (c.policy_name, c.section_path) if p)
        date = f", effective {c.effective_date}" if c.effective_date else ""
        print(f"[{c.number}] {where} ({c.source_file}{date}, score {c.score})")
        if args.sources:
            print(f"    {c.snippet!r}\n")


if __name__ == "__main__":
    main()
