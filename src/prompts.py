"""system + user prompt templates."""
from __future__ import annotations

SYSTEM_PROMPT = (
    "You are an assistant for an internal corporate knowledge base. "
    "Answer questions using ONLY the provided policy excerpts. "
    "Every factual claim in your answer MUST be backed by a citation in the form [#chunk_id]. "
    "If the excerpts do not contain the answer, reply exactly with: "
    '"I could not find this in the provided policies." '
    "Do not invent policies, dates, or numbers."
)


USER_TEMPLATE = """Question:
{question}

Policy excerpts (numbered chunks):
{context}

Instructions:
- Use only information from the excerpts above.
- Cite each claim inline like [#abc123].
- If the answer is not present, say so explicitly.
"""


def render_context(hits) -> str:
    parts = []
    for h in hits:
        loc = h.chunk.location
        header = f"[#{h.chunk.chunk_id}] doc={loc.title}"
        if loc.section:
            header += f" section={loc.section!r}"
        if loc.page_start:
            header += f" page={loc.page_start}"
        parts.append(f"{header}\n{h.chunk.text}")
    return "\n\n---\n\n".join(parts)


def render_user(question: str, hits) -> str:
    return USER_TEMPLATE.format(question=question, context=render_context(hits))
