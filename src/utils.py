"""misc helpers used across modules."""
from __future__ import annotations

import hashlib
import re


_WS_RE = re.compile(r"[ \t]+")
_NL_RE = re.compile(r"\n{3,}")


def normalize_text(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _WS_RE.sub(" ", s)
    s = _NL_RE.sub("\n\n", s)
    return s.strip()


def hash_id(*parts: str, length: int = 16) -> str:
    h = hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()
    return h[:length]


def split_sentences(text: str) -> list[str]:
    """very dumb sentence split. good enough for chunking heuristics."""
    text = text.strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\u201c\u00a3\u00a7])", text)
    return [p.strip() for p in parts if p.strip()]


def approx_token_count(text: str) -> int:
    """rough estimate, ~4 chars per token. avoid pulling tiktoken everywhere."""
    if not text:
        return 0
    return max(1, len(text) // 4)
