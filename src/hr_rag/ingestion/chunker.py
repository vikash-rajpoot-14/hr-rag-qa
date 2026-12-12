"""Split a parsed HR policy into chunks with docling's HybridChunker.

Simple version: docling decides the sections and the token limits. Our .docx
files don't use real Word heading styles, so section_path is often empty or
weak. If retrieval or citations turn out poor, revisit heading detection.
"""

import re
import uuid
from datetime import datetime

import tiktoken
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer
from pydantic import BaseModel

from hr_rag.config import get_settings
from hr_rag.ingestion.parser import ParsedDoc

MAX_TOKENS = 512
HEADER_BUDGET = 32  # room for the "Policy > Section" header we prepend

settings = get_settings()

# Stateless and reusable: build once, like the parser's converter.
_tokenizer = OpenAITokenizer(
    tokenizer=tiktoken.encoding_for_model(settings.embedding_model),
    max_tokens=MAX_TOKENS - HEADER_BUDGET,
)
_chunker = HybridChunker(
    tokenizer=_tokenizer,
    merge_peers=True,
    repeat_table_header=True,
    # Also yield headings that have no body under them. Some of our docs have
    # whole paragraphs mislabelled as headings; without this their text is lost.
    always_emit_headings=True,
)

# "1st April 2024", "Date: 1st April 2026"
_DATE_RE = re.compile(
    r"^(?:date:\s*)?(\d{1,2})\s*(?:st|nd|rd|th)?\s+([A-Za-z]+),?\s+(\d{4})$",
    re.IGNORECASE,
)


class Chunk(BaseModel):
    text: str  # plain chunk text, shown in citations
    embed_text: str  # policy + section + text, what gets embedded
    policy_name: str
    section_path: str
    source_path: str
    chunk_index: int
    chunk_id: str
    allowed_roles: list[str]
    effective_date: str | None = None  # ISO format, e.g. "2024-04-01"


def parse_date(text: str) -> str | None:
    """'1st April 2024' -> '2024-04-01'. None if the text is not just a date."""
    match = _DATE_RE.match(text.replace("**", "").strip())
    if not match:
        return None
    day, month, year = match.groups()
    try:
        return datetime.strptime(f"{day} {month} {year}", "%d %B %Y").date().isoformat()
    except ValueError:
        return None


def find_effective_date(parsed: ParsedDoc) -> str | None:
    """First line of the document that is just a date.

    Uses the markdown because some dates are split into pieces ("15" + "th" +
    " January 2024") that only come together when the doc is rendered.
    """
    for line in parsed.markdown.splitlines():
        if date := parse_date(line.lstrip("#").replace("**", "").replace(" st ", "st ")):
            return date
    return None


def make_chunk_id(source_path: str, index: int) -> str:
    """Deterministic UUID, so re-ingesting overwrites points instead of duplicating."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_path}:{index}"))


def chunk_documents(parsed: ParsedDoc) -> list[Chunk]:
    effective_date = find_effective_date(parsed)
    chunks: list[Chunk] = []

    for doc_chunk in _chunker.chunk(dl_doc=parsed.docling_doc):
        # Dates are not section titles; drop them from the path.
        headings = [h for h in doc_chunk.meta.headings or [] if not parse_date(h)]
        text = doc_chunk.text.replace("**"," ").strip()
        if not text:
            # A heading with no body. Keep it: in our docs docling often labels
            # real content (bullets, whole paragraphs) as headings.
            if not headings:
                continue
            text = headings[-1]

        section_path = " > ".join(headings)
        header = " > ".join(p for p in (parsed.policy_name, section_path) if p)
        index = len(chunks)
        chunks.append(
            Chunk(
                text=text,
                embed_text=f"{header}\n\n{text}",
                policy_name=parsed.policy_name,
                section_path=section_path,
                source_path=parsed.source_path,
                chunk_index=index,
                chunk_id=make_chunk_id(parsed.source_path, index),
                allowed_roles=["all"],  # TODO: decide where role access comes from
                effective_date=effective_date,
            )
        )
    return chunks


if __name__ == "__main__":
    import sys

    from hr_rag.ingestion.parser import parse_document

    # Usage: python -m hr_rag.ingestion.chunker ["Some Policy.docx"]
    # Default: the first leave policy in docs_dir (file names stay out of the code).
    name = sys.argv[1] if len(sys.argv) > 1 else next(settings.docs_dir.glob("Leave Policy*.docx")).name
    parsed = parse_document(settings.docs_dir / name)
    chunks = chunk_documents(parsed)

    sizes = [_tokenizer.count_tokens(c.embed_text) for c in chunks]
    print(f"{parsed.policy_name}: {len(chunks)} chunks, effective_date={chunks[0].effective_date}")
    print(f"tokens min/max/avg: {min(sizes)}/{max(sizes)}/{sum(sizes) // len(sizes)}\n")
    for c in chunks:
        preview = c.text[:120].replace("\n", " ")
        print(f"[{c.chunk_index}] {c.section_path or '(no heading)'}\n     {preview}")
