"""embedding clients. openai for prod, local for dev/tests."""
from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np

log = logging.getLogger(__name__)


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...

    @property
    def dim(self) -> int: ...


class OpenAIEmbedder:
    def __init__(self, model: str = "text-embedding-3-small", batch_size: int = 64):
        from openai import OpenAI

        self._client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self.model = model
        self.batch_size = batch_size
        self._dim = 1536 if "small" in model else 3072

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            resp = self._client.embeddings.create(model=self.model, input=batch)
            out.extend([d.embedding for d in resp.data])
        return np.asarray(out, dtype=np.float32)


class LocalHashEmbedder:
    """deterministic, no-network embedder for offline tests/CI.

    not semantically meaningful. for unit tests only.
    """

    def __init__(self, dim: int = 256):
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, t in enumerate(texts):
            h = hashlib.sha256(t.encode("utf-8")).digest()
            for j in range(self._dim):
                out[i, j] = (h[j % len(h)] / 255.0) - 0.5
            n = np.linalg.norm(out[i]) + 1e-9
            out[i] /= n
        return out


def make_embedder(provider: str, model: str, batch_size: int = 64) -> Embedder:
    """build an embedder.

    `EDSR_EMBED_BACKEND` (openai|local) wins over the config `provider`. When
    the resolved backend is openai but no `OPENAI_API_KEY` is present we fall
    back to the deterministic local hashing embedder, so the whole pipeline
    (ingest, retrieve, eval, api) runs offline with no keys or downloads.
    """
    resolved = os.environ.get("EDSR_EMBED_BACKEND", provider)
    if resolved == "openai" and not os.environ.get("OPENAI_API_KEY"):
        log.warning("no OPENAI_API_KEY set; falling back to local hashing embedder (offline)")
        resolved = "local"
    if resolved == "openai":
        return OpenAIEmbedder(model=model, batch_size=batch_size)
    if resolved == "local":
        return LocalHashEmbedder()
    raise ValueError(f"unknown provider {resolved}")


def cache_path_for(text: str, root: Path) -> Path:
    h = hashlib.sha1(text.encode("utf-8")).hexdigest()
    return root / h[:2] / f"{h}.npy"
