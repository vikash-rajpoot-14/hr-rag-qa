"""Thin LiteLLM wrapper: one place to call any LLM provider with structured output.

LiteLLM speaks the OpenAI format to many providers, so switching from
gpt-4o-mini to Claude or a local model is a config change (HR_RAG_LLM_MODEL),
not a code change. Provider keys are read from the environment (.env).
"""

from typing import TypeVar

import litellm
from pydantic import BaseModel

from hr_rag.config import get_settings

T = TypeVar("T", bound=BaseModel)


def complete_structured(messages: list[dict[str, str]], schema: type[T]) -> T:
    """Call the configured LLM and parse its reply into `schema`."""
    settings = get_settings()
    response = litellm.completion(
        model=settings.llm_model,
        messages=messages,
        response_format=schema,  # the provider enforces this JSON schema
        temperature=settings.llm_temperature,
        num_retries=3,
    )
    return schema.model_validate_json(response.choices[0].message.content)
