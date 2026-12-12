"""Langfuse tracing.

On when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set (in .env), a silent
no-op otherwise, so tests and fresh clones work without an account.

Each question becomes one trace:
    answer_question
    ├── retrieve   (retriever)   question -> chunks + scores
    └── generate
        └── llm    (generation)  messages -> answer, tokens, cost

How it fits together:
  - `@observe` on a function opens an observation (a node in the tree above)
    when the function starts and closes it when it returns. Nested calls become
    children automatically, so the tree mirrors the call stack.
  - `update_span` / `update_generation` fill in the *current* observation
    (input, output, tokens, cost) from inside the decorated function.
  - `propagate_attributes` (a `with` block) puts tags / session id / metadata on
    every observation created inside it, e.g. tags=["api"] for web requests.

Import these from here, not from langfuse, so the on/off switch below always
runs before the Langfuse client is created.
"""

import os

from hr_rag.config import get_settings  # importing config loads .env into os.environ

# ---- On/off switch: must run before `langfuse` is imported ----
if not get_settings().tracing_enabled:
    # No keys: tell Langfuse to stay quiet. Without this it logs
    # "initialized without public_key" on every run.
    os.environ.setdefault("LANGFUSE_TRACING_ENABLED", "false")

from langfuse import get_client, observe, propagate_attributes  # noqa: E402  (after the switch)

__all__ = ["flush", "observe", "propagate_attributes", "update_generation", "update_span"]


def update_span(**kwargs: object) -> None:
    """Set input/output/metadata on the current span (e.g. `retrieve`).

    We pass these by hand because our decorators use capture_input=False: the
    raw arguments include the embedder and Qdrant client, which are noise in a trace.
    """
    if get_settings().tracing_enabled:
        get_client().update_current_span(**kwargs)  # type: ignore[arg-type]


def update_generation(**kwargs: object) -> None:
    """Set LLM details on the current generation: model, prompt, reply, tokens, cost.

    Langfuse uses `usage_details` and `cost_details` for its token and cost
    dashboards, so this is what makes "how much does a question cost?" answerable.
    """
    if get_settings().tracing_enabled:
        get_client().update_current_generation(**kwargs)  # type: ignore[arg-type]


def flush() -> None:
    """Send buffered traces now.

    Traces are sent in the background in batches. A long-running server sends
    them on its own; a short script (CLI, eval) must call this before exiting
    or its last traces are lost.
    """
    if get_settings().tracing_enabled:
        get_client().flush()
