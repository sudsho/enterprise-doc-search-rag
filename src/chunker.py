"""semantic-ish chunker. respects markdown sections and target token budget."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .schema import Chunk, SourceLocation
from .utils import approx_token_count, hash_id, split_sentences


SECTION_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


@dataclass
class ChunkOpts:
    target_tokens: int = 450
    overlap_tokens: int = 60
    min_chunk_tokens: int = 80
    respect_sections: bool = True


def _section_split(text: str) -> list[tuple[str | None, str]]:
    """split into (section_title_or_none, body) pairs based on markdown headers."""
    matches = list(SECTION_RE.finditer(text))
    if not matches:
        return [(None, text)]
    out: list[tuple[str | None, str]] = []
    if matches[0].start() > 0:
        out.append((None, text[: matches[0].start()]))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        out.append((m.group(2).strip(), text[m.end() : end]))
    return out


def _page_for_offset(pages: list[tuple[int, int]], offset: int) -> int | None:
    for page_no, end in pages:
        if offset <= end:
            return page_no
    return pages[-1][0] if pages else None


def chunk_text(
    doc_id: str,
    title: str,
    text: str,
    pages: list[tuple[int, int]],
    opts: ChunkOpts | None = None,
) -> list[Chunk]:
    opts = opts or ChunkOpts()
    if not text or not text.strip():
        return []
    sections = _section_split(text) if opts.respect_sections else [(None, text)]

    out: list[Chunk] = []
    char_cursor = 0
    for section_title, body in sections:
        body_start_offset = text.find(body, char_cursor)
        if body_start_offset < 0:
            body_start_offset = char_cursor
        sentences = split_sentences(body)
        if not sentences:
            char_cursor = body_start_offset + len(body)
            continue

        cur: list[str] = []
        cur_tokens = 0
        chunk_offset = body_start_offset
        emitted_in_section = False
        for sent in sentences:
            t = approx_token_count(sent)
            if cur_tokens + t > opts.target_tokens and cur_tokens >= opts.min_chunk_tokens:
                out.append(
                    _build_chunk(doc_id, title, cur, section_title, chunk_offset, pages)
                )
                emitted_in_section = True
                # overlap: tail sentences from current
                overlap_tail: list[str] = []
                acc = 0
                for s in reversed(cur):
                    acc += approx_token_count(s)
                    overlap_tail.append(s)
                    if acc >= opts.overlap_tokens:
                        break
                overlap_tail.reverse()
                if len(overlap_tail) > len(cur):
                    overlap_tail = overlap_tail[: len(cur)]
                cur = list(overlap_tail)
                cur_tokens = sum(approx_token_count(s) for s in cur)
                chunk_offset = body.find(cur[0], 0) + body_start_offset if cur else chunk_offset
            cur.append(sent)
            cur_tokens += t
        # flush the tail. emit if it clears the min budget, or if it is the whole
        # of a small section that would otherwise be dropped entirely (a section
        # is a semantic unit and should always produce at least one chunk).
        if cur and (cur_tokens >= opts.min_chunk_tokens or not emitted_in_section):
            out.append(
                _build_chunk(doc_id, title, cur, section_title, chunk_offset, pages)
            )

        char_cursor = body_start_offset + len(body)
    return out


def _build_chunk(
    doc_id: str,
    title: str,
    sentences: list[str],
    section: str | None,
    char_start: int,
    pages: list[tuple[int, int]],
) -> Chunk:
    text = " ".join(sentences).strip()
    char_end = char_start + len(text)
    page_start = _page_for_offset(pages, char_start)
    page_end = _page_for_offset(pages, char_end)
    cid = hash_id(doc_id, str(char_start), str(char_end))
    loc = SourceLocation(
        doc_id=doc_id,
        title=title,
        section=section,
        page_start=page_start,
        page_end=page_end,
        char_start=char_start,
        char_end=char_end,
    )
    return Chunk(chunk_id=cid, text=text, location=loc)
