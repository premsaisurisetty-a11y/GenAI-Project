"""Turn an uploaded file (PDF, DOCX, TXT, image) into plain text, line by line."""

from __future__ import annotations

import io
from pathlib import Path

SUPPORTED = {".pdf", ".docx", ".txt", ".md", ".png", ".jpg", ".jpeg"}


class ExtractionError(RuntimeError):
    pass


def extract_text(data: bytes, filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise ExtractionError(f"Unsupported file type {ext!r}. Use one of {sorted(SUPPORTED)}.")
    if ext in {".txt", ".md"}:
        return data.decode("utf-8", errors="replace")
    if ext == ".docx":
        return _docx_text(data)
    if ext == ".pdf":
        text = _pdf_text(data)
        if len(text.strip()) < 40:  # probably a scanned PDF
            text = _pdf_ocr(data)
        return text
    return _image_ocr(data)


def _docx_text(data: bytes) -> str:
    import docx  # python-docx

    doc = docx.Document(io.BytesIO(data))
    lines: list[str] = [p.text for p in doc.paragraphs]
    # Question papers are often tables: one row per question -> one line, cells joined by " | "
    for table in doc.tables:
        for row in table.rows:
            cells = []
            for cell in row.cells:
                t = " ".join(cell.text.split())
                if t and (not cells or cells[-1] != t):  # merged cells repeat their text
                    cells.append(t)
            if cells:
                lines.append(" | ".join(cells))
    return "\n".join(lines)


def _pdf_text(data: bytes) -> str:
    import pymupdf

    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return "\n".join(page.get_text("text", sort=True) for page in doc)


def _pdf_ocr(data: bytes) -> str:
    try:
        import pymupdf
        import pytesseract
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ExtractionError(
            "This PDF has no text layer (scanned). Install pytesseract and Tesseract for OCR."
        ) from exc
    out = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=300)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            out.append(pytesseract.image_to_string(img))
    return "\n".join(out)


def _image_ocr(data: bytes) -> str:
    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:  # pragma: no cover
        raise ExtractionError("Install pytesseract and Tesseract to read images.") from exc
    return pytesseract.image_to_string(Image.open(io.BytesIO(data)))
