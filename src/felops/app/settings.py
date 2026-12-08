"""Centralized application settings (§5.2).

Merges configuration from:
1. Explicit constructor arguments (highest priority)
2. OS environment variables using ``__`` nesting (for example ``EMBEDDING__URL``)
3. Local ``.env`` file
4. ``config/default.yaml`` (shared model and store defaults)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import BaseModel, BeforeValidator, Field, StringConstraints
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from felops.ports.llm import ProviderCaps

if TYPE_CHECKING:
    from felops.adapters.connector import BackendConnectorConfig
    from felops.adapters.embedding import TeiConfig
    from felops.adapters.vector import QdrantConfig


def resolve_project_root() -> Path:
    """Locate repository or container app root across editable and wheel installs."""
    if (Path.cwd() / "config" / "default.yaml").is_file():
        return Path.cwd()
    return Path(__file__).resolve().parents[3]


def resolve_config_path() -> Path:
    """Locate ``config/default.yaml`` across repo, test, and container layouts."""
    configured = os.getenv("FELOPS_CONFIG_PATH")
    if configured and configured.strip():
        return Path(configured.strip())

    return resolve_project_root() / "config" / "default.yaml"


def _blank_to_none(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return value


def _is_placeholder(value: str | None) -> bool:
    if value is None:
        return True
    normalized = value.strip().casefold().replace("-", "_").replace(" ", "_")
    normalized = normalized.strip("<>[]{}")
    return (
        not normalized
        or normalized
        in {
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


OptionalStr = Annotated[str | None, BeforeValidator(_blank_to_none)]
NonBlankStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class EmbeddingSettings(BaseModel):
    """Embedding model defaults (YAML) and endpoint configuration (env)."""

    url: OptionalStr = None
    model_id: NonBlankStr
    dim: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    timeout: float = Field(gt=0)
    truncate: bool = True

    def to_tei_config(self) -> TeiConfig:
        """Build ``TeiConfig`` from merged YAML + env settings."""
        if self.url is None:
            raise ValueError("EMBEDDING__URL is not set; cannot build TeiConfig")
        from felops.adapters.embedding import TeiConfig

        return TeiConfig(
            url=self.url,
            model_id=self.model_id,
            dim=self.dim,
            batch_size=self.batch_size,
            timeout=self.timeout,
            truncate=self.truncate,
        )


class VectorSettings(BaseModel):
    """Vector store defaults (YAML) and connection credentials (env)."""

    url: OptionalStr = None
    api_key: OptionalStr = None
    collection_name: NonBlankStr
    timeout: int = Field(gt=0)

    def to_qdrant_config(self) -> QdrantConfig:
        """Build ``QdrantConfig`` from merged YAML + env settings."""
        if self.url is None:
            raise ValueError("VECTOR__URL is not set; cannot build QdrantConfig")
        from felops.adapters.vector import QdrantConfig

        return QdrantConfig(
            url=self.url,
            api_key=self.api_key,
            collection_name=self.collection_name,
            timeout=self.timeout,
        )


class IngestionFetchSettings(BaseModel):
    """Safety and resource limits for fetching ingestion URLs."""

    timeout_seconds: float = Field(default=15.0, gt=0)
    max_bytes: int = Field(default=1_048_576, gt=0)
    require_https: bool = True
    allowed_hosts: list[str] = Field(default_factory=list)
    allow_private_hosts: list[str] = Field(default_factory=list)
    allowed_content_types: list[str] = Field(default_factory=list)


class IngestionSettings(BaseModel):
    """Ingestion pipeline configuration."""

    fetch: IngestionFetchSettings = Field(default_factory=IngestionFetchSettings)


class LLMSettings(BaseModel):
    """LLM provider defaults (YAML) and API credentials (env)."""

    api_key: OptionalStr = None
    provider: OptionalStr = None
    model: OptionalStr = None
    timeout: float = Field(default=30.0, gt=0)
    tools: bool = True
    json_mode: bool = True
    max_ctx: int = Field(default=131_072, gt=0)

    def to_litellm_config(self) -> dict[str, Any]:
        """Build keyword arguments for the configured LiteLLM adapter."""
        if _is_placeholder(self.api_key):
            raise ValueError("LLM__API_KEY is missing or contains a placeholder")
        if _is_placeholder(self.provider):
            raise ValueError("llm.provider is missing or contains a placeholder")
        return {
            "provider": self.provider,
            "capabilities": ProviderCaps(
                tools=self.tools,
                json_mode=self.json_mode,
                max_ctx=self.max_ctx,
            ),
            "default_model": self.model,
            "api_key": self.api_key,
            "timeout": self.timeout,
        }


def _resolve_relative_path(raw: str) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = resolve_project_root() / path
    return path.resolve()


class PromptSettings(BaseModel):
    """Prompt store configuration."""

    root: str = "prompts"

    def resolve_root(self) -> Path:
        """Resolve the prompt root relative to the project root when needed."""
        return _resolve_relative_path(self.root)


class ToolSettings(BaseModel):
    """Tool registry manifest and initial catalog snapshot paths."""

    subagents_dir: str = "config/subagents"
    catalog_path: str = "fixtures/catalog/catalog.json"

    def resolve_subagents_dir(self) -> Path:
        """Resolve the sub-agent manifest directory relative to the project root."""
        return _resolve_relative_path(self.subagents_dir)

    def resolve_catalog_path(self) -> Path:
        """Resolve the initial catalog snapshot path relative to the project root."""
        return _resolve_relative_path(self.catalog_path)


class AuthSettings(BaseModel):
    """Service-to-service authentication configuration."""

    backend_identity_token: OptionalStr = Field(default=None, repr=False)
    ai_identity_token: OptionalStr = Field(default=None, repr=False)


class BackendSettings(BaseModel):
    """Outbound Backend API configuration and tool-call settings."""

    url: OptionalStr = None
    timeout: float = Field(default=10.0, gt=0)
    max_running_polls: int = Field(default=5, ge=0)
    running_poll_interval: float = Field(default=0.5, gt=0)

    def to_backend_connector_config(
        self, *, ai_identity_token: str | None
    ) -> BackendConnectorConfig:
        """Build ``BackendConnectorConfig`` from merged YAML + env settings."""
        if _is_placeholder(self.url):
            raise ValueError("BACKEND__URL is missing or contains a placeholder")
        if _is_placeholder(ai_identity_token):
            raise ValueError(
                "AUTH__AI_IDENTITY_TOKEN is missing or contains a placeholder"
            )
        from felops.adapters.connector import BackendConnectorConfig

        assert self.url is not None
        assert ai_identity_token is not None
        return BackendConnectorConfig(
            url=self.url,
            ai_identity_token=ai_identity_token,
            timeout=self.timeout,
            max_running_polls=self.max_running_polls,
            running_poll_interval=self.running_poll_interval,
        )


class Settings(BaseSettings):
    """Single source of truth for runtime configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        env_ignore_empty=True,
        extra="ignore",
    )

    embedding: EmbeddingSettings
    vector: VectorSettings
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    prompts: PromptSettings = Field(default_factory=PromptSettings)
    tools: ToolSettings = Field(default_factory=ToolSettings)
    auth: AuthSettings = Field(default_factory=AuthSettings)
    backend: BackendSettings = Field(default_factory=BackendSettings)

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
