"""Thin LiteLLM wrapper: one place to call any LLM provider with structured output.

LiteLLM speaks the OpenAI format to many providers, so switching from
gpt-4o-mini to Claude or a local model is a config change (HR_RAG_LLM_MODEL),
not a code change. Provider keys are read from the environment (.env).
"""

from typing import Any, TypeVar

import litellm
from pydantic import BaseModel

from hr_rag.config import get_settings
from hr_rag.observability.tracing import observe, update_generation

# Any Pydantic model; the function returns an instance of the same type it was given.
T = TypeVar("T", bound=BaseModel)


# as_type="generation" makes Langfuse show this as an LLM call (with model, tokens,
# cost). capture_input/output=False: we log a cleaner version below ourselves.
@observe(name="llm", as_type="generation", capture_input=False, capture_output=False)
def complete_structured(messages: list[dict[str, str]], schema: type[T]) -> T:
    """Call the configured LLM and parse its reply into `schema`."""
    settings = get_settings()
    response = litellm.completion(
        model=settings.llm_model,
        messages=messages,
        response_format=schema,  # the provider enforces this JSON schema
        temperature=settings.llm_temperature,
        num_retries=3,  # retries rate limits and transient network errors
    )
    # The reply is JSON matching `schema`; validate it into a real object.
    result = schema.model_validate_json(response.choices[0].message.content)

    # ---- Tracing: record what was sent, what came back, and what it cost ----
    usage = getattr(response, "usage", None)  # token counts; some providers omit it
    cost = response._hidden_params.get("response_cost")  # USD, from LiteLLM's price table
    update_generation(
        input=messages,
        output=result.model_dump(),
        model=response.model or settings.llm_model,  # exact version, e.g. gpt-4o-mini-2024-07-18
        model_parameters={"temperature": settings.llm_temperature},
        usage_details=(
            {"input": usage.prompt_tokens, "output": usage.completion_tokens} if usage else None
        ),
        cost_details={"total": cost} if cost is not None else None,
    )
    return result


@observe(name="llm_tools", as_type="generation", capture_input=False, capture_output=False)
def complete_with_tools(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
    """Call the LLM with tools it may call. Returns the assistant message as a plain dict:

        {"role": "assistant", "content": "...", "tool_calls": [
            {"id": "...", "type": "function",
             "function": {"name": "search_hr_policies", "arguments": '{"query": "..."}'}}]}

    A plain dict (OpenAI format) so it can go straight back into `messages`.
    """
    settings = get_settings()
    response = litellm.completion(
        model=settings.llm_model,
        messages=messages,
        tools=tools,
        tool_choice="auto",  # the model decides whether to search
        temperature=settings.llm_temperature,
        num_retries=3,
        timeout=30,  # seconds; don't let a hung provider hold the request forever
    )
    message = response.choices[0].message
    tool_calls = [
        {
            "id": call.id,
            "type": "function",
            "function": {"name": call.function.name, "arguments": call.function.arguments},
        }
        for call in message.tool_calls or []
    ]
    result: dict[str, Any] = {"role": "assistant", "content": message.content or ""}
    if tool_calls:
        result["tool_calls"] = tool_calls

    usage = getattr(response, "usage", None)
    cost = response._hidden_params.get("response_cost")
    update_generation(
        input=messages,
        output=result,
        model=response.model or settings.llm_model,
        model_parameters={"temperature": settings.llm_temperature},
        usage_details=(
            {"input": usage.prompt_tokens, "output": usage.completion_tokens} if usage else None
        ),
        cost_details={"total": cost} if cost is not None else None,
    )
    return result
