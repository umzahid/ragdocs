import io
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}


class UnsupportedFileType(Exception):
    pass


@dataclass
class IngestedDocument:
    source: str
    text: str


def load_document(filename: str, file_bytes: bytes) -> IngestedDocument:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileType(f"Unsupported file type: {suffix or '(none)'}")
    if suffix == ".pdf":
        text = _extract_pdf_text(file_bytes)
    else:
        text = file_bytes.decode("utf-8", errors="ignore")
    return IngestedDocument(source=filename, text=text)


def _extract_pdf_text(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages)
