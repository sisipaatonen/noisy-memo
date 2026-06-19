"""Knowledge-base ingestion: parse mixed files into plain text.

One document per file. Unsupported/binary files are skipped with a warning.
Scanned/image-only PDFs (no extractable text) are detected and warned — OCR is
out of scope for v1.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

TEXT_EXT = {".txt", ".md", ".markdown", ".text", ".log", ".rst"}


def _read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _read_unknown(path: Path) -> str:
    # Strict decode so binary files raise (and get skipped) instead of indexing junk.
    return path.read_text(encoding="utf-8")


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _read_docx(path: Path) -> str:
    import docx
    return "\n".join(p.text for p in docx.Document(str(path)).paragraphs)


def _read_csv(path: Path) -> str:
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        return "\n".join(", ".join(row) for row in csv.reader(f))


def _read_html(path: Path) -> str:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
    return soup.get_text(separator="\n")


def load_file(path: Path) -> str | None:
    """Extract plain text from one file, or None if unsupported/empty."""
    ext = path.suffix.lower()
    try:
        if ext in TEXT_EXT:
            text = _read_txt(path)
        elif ext == ".pdf":
            text = _read_pdf(path)
        elif ext == ".docx":
            text = _read_docx(path)
        elif ext == ".csv":
            text = _read_csv(path)
        elif ext in (".html", ".htm"):
            text = _read_html(path)
        else:
            text = _read_unknown(path)
    except Exception as exc:
        print(f"[kb] skip {path.name}: {exc}", file=sys.stderr)
        return None
    text = text.strip()
    if not text:
        print(f"[kb] skip {path.name}: no extractable text (scanned PDF?)", file=sys.stderr)
        return None
    return text


def load_folder(folder: Path) -> list[tuple[str, str]]:
    """Return [(source_label, text)] for every readable file in `folder`."""
    docs: list[tuple[str, str]] = []
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            text = load_file(path)
            if text:
                docs.append((path.name, text))
    return docs
