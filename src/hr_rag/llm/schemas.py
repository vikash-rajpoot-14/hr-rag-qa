from pydantic import BaseModel, Field


class LLMAnswer(BaseModel):
    """What the model must return (enforced with structured output)."""

    answerable: bool = Field(
        description="false ONLY if the sources answer no part of the question; "
        "true if they answer at least part of it"
    )
    answer: str = Field(description="the answer, citing sources inline like [1] or [2][3]")
    cited_sources: list[int] = Field(description="numbers of the sources actually used")


class Citation(BaseModel):
    """A source shown to the user. Built from our own chunk metadata, never from LLM text."""

    number: int
    policy_name: str
    section_path: str
    source_file: str
    effective_date: str | None
    snippet: str
    score: float


class Answer(BaseModel):
    """Final result of one question."""

    question: str
    answer: str
    answerable: bool
    citations: list[Citation]
