"""PDF validation and text extraction service powered by PyMuPDF."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

try:
    import pymupdf  # PyMuPDF 1.24+ / 2.x recommended import
except ImportError:  # pragma: no cover
    import fitz as pymupdf  # Fallback for older PyMuPDF releases


PDF_MAGIC_BYTES = b"%PDF-"


class PDFProcessingError(Exception):
    """Raised when a PDF file fails validation or text extraction."""


@dataclass
class ExtractedPDF:
    """Result container for parsed PDF resume metadata and content."""

    text: str
    page_count: int
    word_count: int
    file_size_bytes: int


def is_allowed_extension(filename: str, allowed_extensions: set[str] | None = None) -> bool:
    """Check whether filename ends with an allowed extension (default: .pdf)."""
    exts = allowed_extensions or {"pdf"}
    if not filename or "." not in filename:
        return False
    return filename.rsplit(".", 1)[1].lower() in exts


def validate_pdf_stream(
    stream: BinaryIO,
    filename: str,
    max_size_bytes: int = 10 * 1024 * 1024,
) -> bytes:
    """Validate extension, size, and PDF magic header from an uploaded stream.

    Returns the raw bytes on success or raises PDFProcessingError with a user-friendly message.
    """
    if not filename or not filename.strip():
        raise PDFProcessingError("No file name provided.")

    if not is_allowed_extension(filename):
        raise PDFProcessingError(
            f"Invalid file format for '{filename}'. Only PDF (.pdf) files are accepted."
        )

    stream.seek(0)
    data = stream.read(max_size_bytes + 1)

    if len(data) == 0:
        raise PDFProcessingError(f"'{filename}' is empty (0 bytes).")

    if len(data) > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        raise PDFProcessingError(
            f"'{filename}' exceeds the maximum allowed file size of {max_mb:.0f} MB."
        )

    # Check the PDF magic header anywhere within the first 1024 bytes (per PDF spec)
    if PDF_MAGIC_BYTES not in data[:1024]:
        raise PDFProcessingError(
            f"'{filename}' is not a valid PDF document (invalid file header)."
        )

    return data


def extract_text_from_pdf(
    source: bytes | Path | str,
    filename: str = "resume.pdf",
    min_words: int = 10,
) -> ExtractedPDF:
    """Extract clean text from a PDF using PyMuPDF and guard against empty/scanned PDFs."""
    doc = None
    try:
        if isinstance(source, bytes):
            file_size = len(source)
            doc = pymupdf.open(stream=source, filetype="pdf")
        else:
            path = Path(source)
            if not path.exists():
                raise PDFProcessingError(f"File '{filename}' could not be found.")
            file_size = path.stat().st_size
            doc = pymupdf.open(str(path))

        if doc.is_encrypted:
            raise PDFProcessingError(
                f"'{filename}' is password-protected/encrypted and cannot be analyzed."
            )

        page_count = doc.page_count
        if page_count == 0:
            raise PDFProcessingError(f"'{filename}' contains zero pages.")

        pages_text: list[str] = []
        for page in doc:
            page_text = page.get_text("text", sort=False) or ""
            if page_text.strip():
                pages_text.append(page_text)

        full_text = "\n".join(pages_text).strip()
        words = full_text.split()
        word_count = len(words)

        if word_count == 0:
            raise PDFProcessingError(
                f"'{filename}' contains no extractable text. It may be a blank or scanned image-only PDF."
            )

        if word_count < min_words:
            raise PDFProcessingError(
                f"'{filename}' has too little readable content ({word_count} words; minimum {min_words} required)."
            )

        return ExtractedPDF(
            text=full_text,
            page_count=page_count,
            word_count=word_count,
            file_size_bytes=file_size,
        )

    except PDFProcessingError:
        raise
    except Exception as exc:
        raise PDFProcessingError(
            f"Could not read '{filename}' as a valid PDF: {exc}"
        ) from exc
    finally:
        if doc is not None:
            doc.close()
