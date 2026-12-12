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
    """'Leave Policy_Acme Corp.docx' -> 'Leave Policy'."""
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
    import sys

    # Usage: python -m hr_rag.ingestion.parser ["Some Policy.docx"]
    # Default: the first leave policy in docs_dir (file names stay out of the code).
    settings = get_settings()
    name = sys.argv[1] if len(sys.argv) > 1 else next(settings.docs_dir.glob("Leave Policy*.docx")).name
    parsed = parse_document(settings.docs_dir / name)
    print(f"policy_name: {parsed.policy_name}\n")
    print(parsed.markdown[:1500])
