"""The Chunk model and its id: plain Python, no docling.

Kept apart from chunker.py on purpose. The chunker imports docling (torch,
layout models), but the API only needs to read chunks back from Qdrant. The
API imports this module, so its image can ship without docling: a few hundred
MB instead of several GB, and no model loading at startup.
"""

import uuid

from pydantic import BaseModel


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


def make_chunk_id(source_path: str, index: int) -> str:
    """Deterministic UUID, so re-ingesting overwrites points instead of duplicating."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_path}:{index}"))
