"""file -> raw text parsers, return text + per-page offsets where applicable."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .utils import normalize_text


@dataclass
class ParsedDoc:
    title: str
    text: str
    pages: list[tuple[int, int]]  # (page_no, end_offset_in_text)
    source_path: str


def parse_pdf(path: Path) -> ParsedDoc:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    chunks: list[str] = []
    pages: list[tuple[int, int]] = []
    cursor = 0
    for i, page in enumerate(reader.pages, start=1):
        t = page.extract_text() or ""
        t = normalize_text(t)
        chunks.append(t)
        cursor += len(t) + 2
        pages.append((i, cursor))
    text = "\n\n".join(chunks)
    title = path.stem
    return ParsedDoc(title=title, text=text, pages=pages, source_path=str(path))


def parse_docx(path: Path) -> ParsedDoc:
    import docx  # python-docx

    d = docx.Document(str(path))
    paras = [p.text for p in d.paragraphs if p.text and p.text.strip()]
    text = normalize_text("\n".join(paras))
    return ParsedDoc(title=path.stem, text=text, pages=[(1, len(text))], source_path=str(path))


def parse_markdown(path: Path) -> ParsedDoc:
    text = normalize_text(path.read_text(encoding="utf-8"))
    return ParsedDoc(title=path.stem, text=text, pages=[(1, len(text))], source_path=str(path))


PARSERS = {".pdf": parse_pdf, ".docx": parse_docx, ".md": parse_markdown, ".markdown": parse_markdown}


def parse_any(path: Path) -> ParsedDoc:
    if not path.exists():
        raise FileNotFoundError(path)
    fn = PARSERS.get(path.suffix.lower())
    if fn is None:
        raise ValueError(f"unsupported file type: {path.suffix}")
    return fn(path)
