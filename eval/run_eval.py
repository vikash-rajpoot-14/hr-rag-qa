"""Score the Q&A pipeline against a golden question set.

For every question we record:
  retrieval_hit   an expected policy is among the retrieved chunks   (no LLM)
  citation_hit    an expected policy is among the answer's citations (no LLM)
  refusal_ok      answered when it should, refused when it should    (no LLM)
  correctness     answer agrees with expected_answer      (deepeval GEval judge)
  faithfulness    answer claims are backed by the chunks  (deepeval)
  context_recall  chunks contain what expected_answer needs (deepeval)

The three LLM metrics run only for answerable questions the pipeline answered.

Usage:
    uv run --group eval python eval/run_eval.py
    uv run --group eval python eval/run_eval.py --limit 5 --out eval/results/try.json
    uv run --group eval python eval/run_eval.py --no-judge     # free: no judge calls
"""

import os

# deepeval sends usage telemetry by default; turn it off. Must be set before importing deepeval.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")

import argparse
import json
import time
from pathlib import Path
from typing import Any

from deepeval.metrics import ContextualRecallMetric, FaithfulnessMetric, GEval
from deepeval.metrics.base_metric import BaseMetric
from deepeval.test_case import LLMTestCase, SingleTurnParams
from pydantic import BaseModel

from hr_rag.config import get_settings
from hr_rag.embeddings.openai_embedder import OpenAIEmbedder
from hr_rag.observability.tracing import flush, observe, propagate_attributes, update_span
from hr_rag.qa import generate, retrieve
from hr_rag.retrieval.vectorstore import VectorStore

EVAL_DIR = Path(__file__).parent
DEFAULT_DATASET = EVAL_DIR / "dataset" / "golden.jsonl"
DEFAULT_OUT = EVAL_DIR / "results" / "baseline.json"

# Judge with a stronger model than the one answering, so it can catch its mistakes.
JUDGE_MODEL = "gpt-4o"
LLM_METRICS = ("correctness", "faithfulness", "context_recall")


class GoldenItem(BaseModel):
    """One line of golden.jsonl."""

    id: str
    question: str
    expected_answer: str = ""
    expected_sources: list[str] = []
    category: str  # fact, table, section_label, multi_policy, not_in_docs, paraphrase
    answerable: bool = True  # False = the right answer is to refuse


def load_dataset(path: Path) -> list[GoldenItem]:
    """Read and validate golden.jsonl; stop with the line number on a bad line."""
    items = []
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            items.append(GoldenItem.model_validate_json(line))
        except ValueError as e:
            raise SystemExit(f"{path}:{line_no}: bad line: {e}") from e
    ids = [item.id for item in items]
    if len(ids) != len(set(ids)):
        raise SystemExit(f"{path}: duplicate ids")
    return items


def check_sources(items: list[GoldenItem], store: VectorStore) -> None:
    """Fail fast on a misspelt policy name: it would silently count as a retrieval miss."""
    points, _ = store.client.scroll(store.collection, limit=10_000, with_payload=["policy_name"])
    known = {p.payload["policy_name"] for p in points if p.payload}
    unknown = {(i.id, s) for i in items for s in i.expected_sources if s not in known}
    if unknown:
        lines = "\n".join(f"  {qid}: {src!r}" for qid, src in sorted(unknown))
        raise SystemExit(f"Unknown expected_sources:\n{lines}\nKnown policies: {sorted(known)}")


def make_judges(model: str) -> dict[str, BaseMetric]:
    """The LLM-judged metrics. Each one asks `model` to score a test case from 0 to 1."""
    # GEval = a custom metric defined by plain-English steps. Ours checks the
    # answer against the expected answer, being strict about numbers.
    correctness = GEval(
        name="Correctness",
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        evaluation_steps=[
            "Check whether every fact in the expected output (numbers, durations, "
            "amounts, conditions) appears in the actual output with the same value.",
            "A different number, period or condition from the expected output is a serious error.",
            "Extra correct detail or citation markers like [1] are fine; do not penalise them.",
            "If the actual output says the information is not available but the expected "
            "output gives an answer, the score is 0.",
        ],
        model=model,
    )
    return {
        "correctness": correctness,
        # Does every claim in the answer appear in the retrieved chunks? (catches made-up facts)
        "faithfulness": FaithfulnessMetric(model=model),
        # Do the retrieved chunks contain everything the expected answer needs? (retrieval quality)
        "context_recall": ContextualRecallMetric(model=model),
    }


def judge(judges: dict[str, BaseMetric], case: LLMTestCase) -> dict[str, Any]:
    """Run every judge on one test case; keep the score and the judge's reason."""
    scores: dict[str, Any] = {}
    for name, metric in judges.items():
        try:
            metric.measure(case)
            scores[name] = round(metric.score, 3)
            scores[f"{name}_reason"] = metric.reason
        except Exception as e:  # one failed judge call shouldn't kill the run
            scores[name] = None
            scores[f"{name}_reason"] = f"judge error: {e}"
    return scores


# One Langfuse trace per question, holding its retrieve + generate steps.
@observe(name="eval_question", capture_input=False, capture_output=False)
def run_pipeline(question: str, embedder: OpenAIEmbedder, store: VectorStore):
    hits = retrieve(question, embedder=embedder, store=store)
    answer = generate(question, hits)
    update_span(input=question, output=answer.answer)
    return hits, answer


def evaluate_item(
    item: GoldenItem,
    *,
    embedder: OpenAIEmbedder,
    store: VectorStore,
    judges: dict[str, BaseMetric] | None,
) -> dict[str, Any]:
    """Run one golden question through the pipeline and score it. Returns one result row."""
    # ---- 1. Run the real pipeline (traced, tagged "eval" + category) ----
    start = time.perf_counter()
    with propagate_attributes(tags=["eval", item.category], metadata={"eval_id": item.id}):
        hits, answer = run_pipeline(item.question, embedder, store)
    seconds = round(time.perf_counter() - start, 2)

    # ---- 2. Free checks: compare policy names, no LLM needed ----
    retrieved = [h.chunk.policy_name for h in hits]
    cited = [c.policy_name for c in answer.citations]
    expected = set(item.expected_sources)

    row: dict[str, Any] = {
        "id": item.id,
        "category": item.category,
        "question": item.question,
        "expected_answer": item.expected_answer,
        "answer": answer.answer,
        "answerable_expected": item.answerable,
        "answerable_got": answer.answerable,
        "refusal_ok": answer.answerable == item.answerable,
        # None = not applicable (nothing expected to be found)
        "retrieval_hit": bool(expected & set(retrieved)) if expected else None,
        "citation_hit": bool(expected & set(cited)) if expected and item.answerable else None,
        "retrieved": [
            f"{h.chunk.policy_name} > {h.chunk.section_path} ({h.score:.3f})" for h in hits
        ],
        "cited": cited,
        "seconds": seconds,
    }

    # ---- 3. LLM-judged checks ----
    # Skipped for refusals: there is no answer text to judge.
    if judges and item.answerable and answer.answerable:
        case = LLMTestCase(
            input=item.question,
            actual_output=answer.answer,
            expected_output=item.expected_answer,
            retrieval_context=[h.chunk.embed_text for h in hits],
        )
        row |= judge(judges, case)
    return row


def mean(values: list[Any]) -> float | None:
    """Average, ignoring None (= metric not applicable). True/False count as 1/0."""
    numbers = [float(v) for v in values if v is not None]
    return round(sum(numbers) / len(numbers), 3) if numbers else None


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Average every metric overall and per category."""
    keys = ("refusal_ok", "retrieval_hit", "citation_hit", *LLM_METRICS)
    summary: dict[str, Any] = {"n": len(rows)}
    summary |= {k: mean([r.get(k) for r in rows]) for k in keys}
    summary["by_category"] = {
        cat: {"n": len(group)} | {k: mean([r.get(k) for r in group]) for k in keys}
        for cat in sorted({r["category"] for r in rows})
        for group in [[r for r in rows if r["category"] == cat]]
    }
    return summary


def print_report(summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    """Print the per-category table, then every failed question to look at."""

    def fmt(v: float | None) -> str:
        return "  -  " if v is None else f"{v:5.2f}"

    cols = ("refusal_ok", "retrieval_hit", "citation_hit", *LLM_METRICS)
    print(f"\n{'category':<15}{'n':>3}  " + "  ".join(f"{c[:12]:>12}" for c in cols))
    lines = [*summary["by_category"].items(), ("ALL", summary)]
    for cat, s in lines:
        print(f"{cat:<15}{s['n']:>3}  " + "  ".join(f"{fmt(s[c]):>12}" for c in cols))

    failures = [
        r
        for r in rows
        if not r["refusal_ok"]
        or r["retrieval_hit"] is False
        or (r.get("correctness") is not None and r["correctness"] < 0.5)
    ]
    if failures:
        print("\nFailures:")
        for r in failures:
            print(f"  {r['id']} [{r['category']}] {r['question']}")
            print(f"     expected: {r['expected_answer'] or '(refuse)'}")
            print(f"     got:      {r['answer'][:150]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the golden-set eval.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM judge metrics")
    parser.add_argument("--judge-model", default=JUDGE_MODEL)
    args = parser.parse_args()

    # ---- Setup ----
    items = load_dataset(args.dataset)[: args.limit]
    judges = None if args.no_judge else make_judges(args.judge_model)
    embedder, store = OpenAIEmbedder(), VectorStore()
    check_sources(items, store)

    # ---- Run every question ----
    rows = []
    for i, item in enumerate(items, start=1):
        print(f"[{i}/{len(items)}] {item.id}: {item.question}", flush=True)
        rows.append(evaluate_item(item, embedder=embedder, store=store, judges=judges))
    store.client.close()
    flush()  # send the eval traces to Langfuse before exiting

    # ---- Save: config is stored too, so two result files can be compared fairly ----
    settings = get_settings()
    summary = summarize(rows)
    report = {
        "config": {
            "dataset": str(args.dataset),
            "llm_model": settings.llm_model,
            "embedding_model": settings.embedding_model,
            "top_k": settings.top_k,
            "judge_model": None if args.no_judge else args.judge_model,
        },
        "summary": summary,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print_report(summary, rows)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
