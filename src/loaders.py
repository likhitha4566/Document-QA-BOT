"""
loaders.py - Document loading and text extraction.

Supports PDF, TXT, and DOCX formats.
Each loader returns a list of page-level dicts:
    {"text": str, "metadata": {"source": filename, "page": int}}
"""

import os
from typing import List, Dict, Any

from pypdf import PdfReader
from docx import Document


# ─── Type alias ───────────────────────────────────────────────────────────────
PageDict = Dict[str, Any]


def load_pdf(file_path: str) -> List[PageDict]:
    """Extract text page-by-page from a PDF file."""
    pages: List[PageDict] = []
    file_name = os.path.basename(file_path)

    try:
        reader = PdfReader(file_path)
        for idx, page in enumerate(reader.pages):
            raw = page.extract_text() or ""
            clean = " ".join(raw.split())   # collapse whitespace
            if clean:
                pages.append({
                    "text": clean,
                    "metadata": {"source": file_name, "page": idx + 1}
                })
    except Exception as exc:
        print(f"  [ERROR] Could not read PDF '{file_name}': {exc}")

    return pages


def load_txt(file_path: str) -> List[PageDict]:
    """Read a plain-text file as a single 'page'."""
    file_name = os.path.basename(file_path)
    pages: List[PageDict] = []

    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as fh:
            text = fh.read().strip()
        if text:
            pages.append({
                "text": text,
                "metadata": {"source": file_name, "page": 1}
            })
    except Exception as exc:
        print(f"  [ERROR] Could not read TXT '{file_name}': {exc}")

    return pages


def load_docx(file_path: str) -> List[PageDict]:
    """
    Extract text from a DOCX file.
    Paragraphs are grouped into ~1000-char 'pages' so metadata stays meaningful.
    """
    file_name = os.path.basename(file_path)
    pages: List[PageDict] = []

    try:
        doc = Document(file_path)
        buffer = []
        page_num = 1

        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            buffer.append(text)

            # Flush to a new page when buffer grows large enough
            joined = " ".join(buffer)
            if len(joined) >= 1000:
                pages.append({
                    "text": joined,
                    "metadata": {"source": file_name, "page": page_num}
                })
                buffer = []
                page_num += 1

        # Flush any remaining text
        if buffer:
            pages.append({
                "text": " ".join(buffer),
                "metadata": {"source": file_name, "page": page_num}
            })

    except Exception as exc:
        print(f"  [ERROR] Could not read DOCX '{file_name}': {exc}")

    return pages


# ── Router ────────────────────────────────────────────────────────────────────

def load_document(file_path: str) -> List[PageDict]:
    """Detect file type and dispatch to the correct loader."""
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        return load_pdf(file_path)
    elif ext == ".txt":
        return load_txt(file_path)
    elif ext == ".docx":
        return load_docx(file_path)
    else:
        print(f"  [SKIP] Unsupported file type: {file_path}")
        return []


def load_all_documents(data_dir: str) -> List[PageDict]:
    """
    Walk through the data directory and load every supported document.
    Returns a flat list of all page dicts across all files.
    """
    from src.config import SUPPORTED_EXTENSIONS

    all_pages: List[PageDict] = []
    files = sorted(os.listdir(data_dir))

    for fname in files:
        ext = os.path.splitext(fname)[1].lower()
        if ext not in SUPPORTED_EXTENSIONS:
            continue

        full_path = os.path.join(data_dir, fname)
        print(f"  Loading: {fname}")
        pages = load_document(full_path)
        print(f"    -> {len(pages)} page(s) extracted")
        all_pages.extend(pages)

    return all_pages
