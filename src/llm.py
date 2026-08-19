"""thin LLM provider abstraction. supports openai + anthropic."""
from __future__ import annotations

import logging
import os
import re
from typing import Protocol

log = logging.getLogger(__name__)


class LLM(Protocol):
    def complete(self, system: str, user: str, **kwargs) -> str: ...


class OpenAILLM:
    def __init__(self, model: str, temperature: float = 0.0, max_tokens: int = 700):
        from openai import OpenAI

        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, system: str, user: str, **kwargs) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=kwargs.get("temperature", self.temperature),
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
        )
        return resp.choices[0].message.content or ""


class AnthropicLLM:
    def __init__(self, model: str, temperature: float = 0.0, max_tokens: int = 700):
        from anthropic import Anthropic

        self.client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, system: str, user: str, **kwargs) -> str:
        resp = self.client.messages.create(
            model=self.model,
            system=system,
            messages=[{"role": "user", "content": user}],
            temperature=kwargs.get("temperature", self.temperature),
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
        )
        return resp.content[0].text if resp.content else ""


# exact string the refusal check in generate.py looks for
REFUSAL_TEXT = "I could not find this in the provided policies."

_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "are",
    "be", "was", "were", "at", "by", "with", "as", "that", "this", "it", "from",
    "how", "what", "when", "which", "who", "whom", "do", "does", "did", "must",
    "may", "can", "will", "would", "should", "has", "have", "had", "you", "your",
    "we", "our", "they", "their", "i", "me", "my", "than", "then", "there",
    "long", "much", "many", "any", "after", "before", "within", "into", "about",
}


def _content_tokens(s: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in _STOPWORDS and len(t) > 1}


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text.strip())
    return [p.strip() for p in parts if p.strip()]


class LocalExtractiveLLM:
    """offline, no-key extractive generator.

    Reads the retrieved excerpts back out of the rendered user prompt (each is
    tagged with its `[#chunk_id]`), ranks their sentences by lexical overlap
    with the question, and stitches the best few into a short answer with every
    sentence carrying its `[#chunk_id]` citation. Deterministic, so the offline
    demo and CI are reproducible. If nothing overlaps the question it returns
    the exact refusal string the pipeline expects.
    """

    def __init__(self, max_sentences: int = 3, min_overlap: int = 1):
        self.max_sentences = max_sentences
        self.min_overlap = min_overlap

    @staticmethod
    def _parse_prompt(user: str) -> tuple[str, list[tuple[str, str]]]:
        qm = re.search(r"Question:\s*\n(.*?)\n\s*\n", user, re.DOTALL)
        question = qm.group(1).strip() if qm else user
        blocks: list[tuple[str, str]] = []
        for part in user.split("\n\n---\n\n"):
            m = re.search(r"\[#([a-f0-9]{6,32})\]", part)
            if not m:
                continue
            body = part[part.index("\n", m.end()) + 1:] if "\n" in part[m.end():] else ""
            blocks.append((m.group(1), body.strip()))
        return question, blocks

    def complete(self, system: str, user: str, **kwargs) -> str:
        question, blocks = self._parse_prompt(user)
        if not blocks:
            return REFUSAL_TEXT
        q_tokens = _content_tokens(question)
        scored: list[tuple[int, str, str]] = []
        for cid, body in blocks:
            for sent in _split_sentences(body):
                overlap = len(q_tokens & _content_tokens(sent))
                if overlap >= self.min_overlap:
                    scored.append((overlap, cid, sent))
        if not scored:
            return REFUSAL_TEXT
        # stable, deterministic order: strongest overlap first, keep prompt order for ties
        scored = sorted(enumerate(scored), key=lambda x: (-x[1][0], x[0]))
        picked = [s for _, s in scored[: self.max_sentences]]
        return " ".join(f"{sent} [#{cid}]" for _, cid, sent in picked)


def make_llm(provider: str, model: str, temperature: float = 0.0, max_tokens: int = 700) -> LLM:
    """build an LLM client.

    `EDSR_LLM_BACKEND` (openai|anthropic|local) wins over the config `provider`.
    When the resolved backend needs an API key that is not present we fall back
    to the local extractive generator so answers still work fully offline.
    """
    resolved = os.environ.get("EDSR_LLM_BACKEND", provider)
    if resolved == "openai" and not os.environ.get("OPENAI_API_KEY"):
        log.warning("no OPENAI_API_KEY set; falling back to local extractive generator (offline)")
        resolved = "local"
    if resolved == "anthropic" and not os.environ.get("ANTHROPIC_API_KEY"):
        log.warning("no ANTHROPIC_API_KEY set; falling back to local extractive generator (offline)")
        resolved = "local"
    if resolved == "openai":
        return OpenAILLM(model, temperature, max_tokens)
    if resolved == "anthropic":
        return AnthropicLLM(model, temperature, max_tokens)
    if resolved == "local":
        return LocalExtractiveLLM()
    raise ValueError(f"unknown provider: {resolved}")


class StubLLM:
    """fake LLM for tests. echoes the question and includes first chunk id."""

    def complete(self, system: str, user: str, **kwargs) -> str:
        # find first [#xxx] in user
        m = re.search(r"\[#([a-f0-9]+)\]", user)
        cid = m.group(1) if m else "stub00"
        return f"stub answer based on excerpt [#{cid}]."
