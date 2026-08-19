"""runtime settings, loaded from env + config yaml."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class IngestCfg(BaseModel):
    source_dir: str
    output_dir: str
    chunking: dict[str, Any]


class EmbedCfg(BaseModel):
    provider: str
    model: str
    batch_size: int = 64
    cache_dir: str | None = None


class ChromaCfg(BaseModel):
    persist_dir: str
    collection: str = "policies"


class StoreCfg(BaseModel):
    backend: str = "chroma"
    chroma: ChromaCfg
    pgvector: dict[str, Any] = Field(default_factory=dict)
    bm25: dict[str, Any] = Field(default_factory=dict)


class RetrieveCfg(BaseModel):
    top_k_dense: int = 10
    top_k_bm25: int = 10
    fusion: str = "rrf"
    rrf_k: int = 60
    final_k: int = 6


class GenerateCfg(BaseModel):
    provider: str = "openai"
    model: str = "gpt-4-turbo-preview"
    temperature: float = 0.0
    max_tokens: int = 700
    cite_style: str = "bracket"
    refuse_when_no_context: bool = True


class EvalCfg(BaseModel):
    metrics: list[str]
    judge_model: str
    sample_n: int | None = None


class ApiCfg(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    cors_allow_origins: list[str] = Field(default_factory=lambda: ["*"])


class AppConfig(BaseModel):
    ingest: IngestCfg
    embed: EmbedCfg
    store: StoreCfg
    retrieve: RetrieveCfg
    generate: GenerateCfg
    eval: EvalCfg
    api: ApiCfg
    logging: dict[str, Any] = Field(default_factory=dict)


class EnvSettings(BaseSettings):
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    log_level: str = "INFO"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


def _deep_merge(base: dict, over: dict) -> dict:
    """recursively merge `over` into a copy of `base` (dicts merged, scalars replaced)."""
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(
    path: str | Path = "configs/default.yaml",
    overrides: dict[str, Any] | None = None,
) -> AppConfig:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    with p.open() as f:
        raw = yaml.safe_load(f)
    if overrides:
        raw = _deep_merge(raw, overrides)
    return AppConfig(**raw)


def env() -> EnvSettings:
    return EnvSettings()  # reads .env


def root_dir() -> Path:
    return Path(os.environ.get("EDSR_ROOT", Path.cwd())).resolve()
