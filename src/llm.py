"""thin LLM provider abstraction. supports openai + anthropic."""
from __future__ import annotations

import logging
import os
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


def make_llm(provider: str, model: str, temperature: float = 0.0, max_tokens: int = 700) -> LLM:
    if provider == "openai":
        return OpenAILLM(model, temperature, max_tokens)
    if provider == "anthropic":
        return AnthropicLLM(model, temperature, max_tokens)
    raise ValueError(f"unknown provider: {provider}")


class StubLLM:
    """fake LLM for tests. echoes the question and includes first chunk id."""

    def complete(self, system: str, user: str, **kwargs) -> str:
        # find first [#xxx] in user
        import re

        m = re.search(r"\[#([a-f0-9]+)\]", user)
        cid = m.group(1) if m else "stub00"
        return f"stub answer based on excerpt [#{cid}]."
