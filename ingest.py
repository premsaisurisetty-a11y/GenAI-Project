"""Read locally uploaded papers and course handouts."""
from io import BytesIO
import os
from pathlib import Path
import re

from pypdf import PdfReader

from engine import parse_outcomes


def pdf_text(data: bytes, ocr: bool, language: str) -> str:
    reader = PdfReader(BytesIO(data))
    pages = [page.extract_text() or "" for page in reader.pages]
    missing = [i for i, page in enumerate(pages) if not re.search(r"\w", page)]
    if missing and ocr:
        import pymupdf

        local_data = Path(__file__).resolve().parent / "data" / "tessdata"
        tessdata = os.getenv("TESSDATA_PREFIX") or (str(local_data) if local_data.is_dir() else None)
        try:
            with pymupdf.open(stream=data, filetype="pdf") as document:
                for index in missing:
                    page = document[index]
                    text_page = page.get_textpage_ocr(language=language, dpi=200, full=True, tessdata=tessdata)
                    pages[index] = page.get_text(textpage=text_page)
        except (RuntimeError, OSError) as exc:
            raise ValueError("OCR failed. Check that Tesseract language data is installed and TESSDATA_PREFIX points to it.") from exc
    if not any(page.strip() for page in pages):
        raise ValueError("No readable text. Enable OCR for a scanned PDF.")
    return "\n".join(pages)


def read_document(name: str, data: bytes, ocr: bool = False, language: str = "eng") -> str:
    match Path(name).suffix.lower():
        case ".txt":
            return data.decode("utf-8-sig")
        case ".pdf":
            return pdf_text(data, ocr, language)
        case _:
            raise ValueError("Upload a PDF or UTF-8 text file.")


def read_handout(text: str) -> dict[str, str]:
    lines = []
    for line in text.splitlines():
        match = re.match(r"^\s*(CO\s*\d+)\s*[:.\-]?\s+(.+)", line, re.I)
        if match:
            lines.append(f"{match.group(1)}: {match.group(2)}")
        elif re.match(r"^\s*CO\s*\d+\s*[:.\-]", line, re.I):
            lines.append(line)
    return parse_outcomes("\n".join(lines))
