"""orchestrate retrieval + LLM call + citation parsing."""
from __future__ import annotations

import logging
import re
from typing import Any

from .prompts import SYSTEM_PROMPT, render_user
from .schema import AnswerWithCitations, Citation, Hit

log = logging.getLogger(__name__)


_CITE_RE = re.compile(r"\[#([a-f0-9]{6,32})\]")
REFUSAL_TEXT = "I could not find this in the provided policies."


def parse_citations(answer: str, hits: list[Hit]) -> tuple[list[Citation], list[str]]:
    by_id = {h.chunk.chunk_id: h for h in hits}
    used: list[str] = []
    seen: set[str] = set()
    cites: list[Citation] = []
    for m in _CITE_RE.finditer(answer):
        cid = m.group(1)
        if cid in seen:
            continue
        seen.add(cid)
        h = by_id.get(cid)
        if h is None:
            log.warning("model cited unknown chunk %s", cid)
            continue
        used.append(cid)
        cites.append(
            Citation(
                chunk_id=cid,
                doc_id=h.chunk.location.doc_id,
                title=h.chunk.location.title,
                section=h.chunk.location.section,
                page=h.chunk.location.page_start,
                char_start=h.chunk.location.char_start,
                char_end=h.chunk.location.char_end,
                quote=h.chunk.text[:280],
            )
        )
    return cites, used


def is_refusal(answer: str) -> bool:
    return REFUSAL_TEXT.lower() in answer.lower()


def answer_with_citations(
    question: str,
    hits: list[Hit],
    llm,
    refuse_when_no_context: bool = True,
) -> AnswerWithCitations:
    if not hits and refuse_when_no_context:
        return AnswerWithCitations(answer=REFUSAL_TEXT, refusal=True)
    user = render_user(question, hits)
    answer = llm.complete(SYSTEM_PROMPT, user)
    cites, used = parse_citations(answer, hits)
    return AnswerWithCitations(
        answer=answer,
        citations=cites,
        used_chunks=used,
        refusal=is_refusal(answer),
    )
