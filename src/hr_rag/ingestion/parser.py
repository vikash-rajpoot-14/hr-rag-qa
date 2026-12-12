from pathlib import Path

from docling.document_converter import DocumentConverter
from docling_core.types.doc import DoclingDocument
from pydantic import BaseModel

from hr_rag.config import get_settings

# Building a converter loads models, so do it once and reuse it.
_converter = DocumentConverter()


class ParsedDoc(BaseModel):
    policy_name: str
    source_path: str
    markdown: str
    docling_doc: DoclingDocument  # structured doc, needed by the chunker


def clean_policy_name(path: Path) -> str:
    """'Leave Policy_Idea Clan.docx' -> 'Leave Policy'."""
    return path.stem.split("_")[0].strip()


def parse_document(path: Path) -> ParsedDoc:
    doc = _converter.convert(path).document
    return ParsedDoc(
        policy_name=clean_policy_name(path),
        source_path=str(path),
        markdown=doc.export_to_markdown(),
        docling_doc=doc,
    )


if __name__ == "__main__":
    settings = get_settings()
    parsed = parse_document(settings.docs_dir / "Leave Policy_Idea Clan.docx")
    print(f"policy_name: {parsed.policy_name}\n")
    print(parsed.markdown[:1500])
