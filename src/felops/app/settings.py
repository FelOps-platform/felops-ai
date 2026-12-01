"""Centralized application settings (§5.2).

Merges configuration from:
1. Explicit constructor arguments (highest priority)
2. OS environment variables (for example from Docker Compose)
3. Local ``.env`` file
4. ``config/default.yaml`` (shared model and store defaults)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from felops.adapters.embedding import TeiConfig
from felops.adapters.vector import QdrantConfig
from felops.ports.llm import ProviderCaps


def resolve_config_path() -> Path:
    """Locate ``config/default.yaml`` across repo, test, and container layouts."""
    configured = os.getenv("FELOPS_CONFIG_PATH")
    if configured and configured.strip():
        return Path(configured.strip())

    cwd_candidate = Path.cwd() / "config" / "default.yaml"
    if cwd_candidate.is_file():
        return cwd_candidate

    return Path(__file__).resolve().parents[3] / "config" / "default.yaml"


class EmbeddingSettings(BaseModel):
    """Embedding model defaults loaded from ``config/default.yaml``."""

    model_id: str = Field(min_length=1)
    dim: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    timeout: float = Field(gt=0)
    truncate: bool = True


class VectorSettings(BaseModel):
    """Vector store defaults loaded from ``config/default.yaml``."""

    collection_name: str = Field(min_length=1)
    timeout: int = Field(gt=0)


class IngestionFetchSettings(BaseModel):
    """Safety and resource limits for fetching ingestion URLs."""

    timeout_seconds: float = Field(default=15.0, gt=0)
    max_bytes: int = Field(default=1_048_576, gt=0)
    require_https: bool = True
    allowed_hosts: list[str] = Field(default_factory=list)
    allow_private_hosts: list[str] = Field(default_factory=list)
    allowed_content_types: list[str] = Field(default_factory=list)


class IngestionSettings(BaseModel):
    fetch: IngestionFetchSettings = Field(default_factory=IngestionFetchSettings)


class LLMSettings(BaseModel):
    provider: str | None = None
    model: str | None = None
    timeout: float = Field(default=30.0, gt=0)
    tools: bool = True
    json_mode: bool = True
    max_ctx: int = Field(default=131_072, gt=0)


class PromptSettings(BaseModel):
    source: Literal["file"] = "file"
    root: str = "prompts"


def _blank_to_none(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _is_placeholder(value: str | None) -> bool:
    if value is None:
        return True
    normalized = value.strip().casefold().replace("-", "_").replace(" ", "_")
    normalized = normalized.strip("<>[]{}")
    return (
        not normalized
        or normalized in {
            "api_key",
            "provider",
            "placeholder",
            "changeme",
            "change_me",
            "none",
            "null",
        }
        or normalized.startswith(
            ("your_", "replace_", "insert_", "example_", "placeholder", "changeme")
        )
    )


class Settings(BaseSettings):
    """Single source of truth for runtime configuration and adapter configs."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore"
    )

    embedding: EmbeddingSettings
    vector: VectorSettings
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    prompts: PromptSettings = Field(default_factory=PromptSettings)

    embedding_url: str | None = None
    embedding_model_id: str | None = None
    embedding_dim: int | None = Field(default=None, gt=0)

    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    api_key: str | None = None
    llm_provider: str | None = None
    llm_model: str | None = None

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        **sources: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            sources["init_settings"],
            sources["env_settings"],
            sources["dotenv_settings"],
            YamlConfigSettingsSource(settings_cls, yaml_file=resolve_config_path()),
            sources["file_secret_settings"],
        )

    @model_validator(mode="after")
    def _apply_flat_overrides(self) -> Settings:
        self.embedding_url = _blank_to_none(self.embedding_url)
        self.embedding_model_id = _blank_to_none(self.embedding_model_id)
        self.qdrant_url = _blank_to_none(self.qdrant_url)
        self.qdrant_api_key = _blank_to_none(self.qdrant_api_key)
        self.api_key = _blank_to_none(self.api_key)
        self.llm_provider = _blank_to_none(self.llm_provider)
        self.llm_model = _blank_to_none(self.llm_model)
        self.llm.provider = _blank_to_none(self.llm.provider)
        self.llm.model = _blank_to_none(self.llm.model)

        if self.embedding_model_id is not None:
            self.embedding.model_id = self.embedding_model_id
        if self.embedding_dim is not None:
            self.embedding.dim = self.embedding_dim
        if self.llm_provider is not None:
            self.llm.provider = self.llm_provider
        if self.llm_model is not None:
            self.llm.model = self.llm_model
        return self

    def to_litellm_config(self) -> dict[str, Any]:
        """Build keyword arguments for the configured LiteLLM adapter."""
        if _is_placeholder(self.api_key):
            raise ValueError("API_KEY is missing or contains a placeholder")
        if _is_placeholder(self.llm.provider):
            raise ValueError("llm.provider is missing or contains a placeholder")
        return {
            "provider": self.llm.provider,
            "capabilities": ProviderCaps(
                tools=self.llm.tools,
                json_mode=self.llm.json_mode,
                max_ctx=self.llm.max_ctx,
            ),
            "default_model": self.llm.model,
            "api_key": self.api_key,
            "timeout": self.llm.timeout,
        }

    def resolve_prompts_root(self) -> Path:
        """Resolve the prompt root relative to the repository when needed."""
        root = Path(self.prompts.root).expanduser()
        if not root.is_absolute():
            root = resolve_config_path().parents[1] / root
        return root.resolve()

    def to_tei_config(self) -> TeiConfig:
        """Build `TeiConfig` from centralized YAML + env settings."""
        if self.embedding_url is None:
            raise ValueError("EMBEDDING_URL is not set; cannot build TeiConfig")
        return TeiConfig(
            url=self.embedding_url,
            model_id=self.embedding.model_id,
            dim=self.embedding.dim,
            batch_size=self.embedding.batch_size,
            timeout=self.embedding.timeout,
            truncate=self.embedding.truncate,
        )

    def to_qdrant_config(self) -> QdrantConfig:
        """Build `QdrantConfig` from centralized YAML + env settings."""
        if self.qdrant_url is None:
            raise ValueError("QDRANT_URL is not set; cannot build QdrantConfig")
        return QdrantConfig(
            url=self.qdrant_url,
            api_key=self.qdrant_api_key,
            collection_name=self.vector.collection_name,
            timeout=self.vector.timeout,
        )
