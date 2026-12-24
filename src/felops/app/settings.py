"""Centralized application settings (§5.2).

Merges configuration from:
1. Explicit constructor arguments (highest priority)
2. OS environment variables using ``__`` nesting (for example ``EMBEDDING__URL``)
3. Local ``.env`` file
4. ``config/default.yaml`` (shared model and store defaults)
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from felops.adapters.postgres.config import PostgresConfig, redact_dsn, validate_postgres_dsn
from felops.domain.ingestion import ChunkingConfig
from felops.ports.llm import ProviderCaps

if TYPE_CHECKING:
    from felops.adapters.connector import BackendConnectorConfig
    from felops.adapters.embedding import TeiConfig
    from felops.adapters.ingestion._docx_config import DocxParserConfig
    from felops.adapters.ingestion._pdf_config import PdfParserConfig
    from felops.adapters.ingestion._url_config import UrlParserConfig
    from felops.adapters.vector import QdrantConfig
    from felops.services.guardrails.engine import GuardrailsConfig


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
    if isinstance(value, SecretStr):
        stripped = value.get_secret_value().strip()
        return SecretStr(stripped) if stripped else None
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
OptionalSecretStr = Annotated[SecretStr | None, BeforeValidator(_blank_to_none)]
NonBlankStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class EmbeddingSettings(BaseModel):
    """Embedding model defaults (YAML) and endpoint configuration (env)."""

    url: OptionalStr = None
    model_id: NonBlankStr
    dim: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    timeout: float = Field(gt=0, allow_inf_nan=False)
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


class IngestionChunkingSettings(BaseModel):
    """Chunking strategy and size bounds for normalized Markdown ingestion."""

    strategy: Literal["heading", "fixed"] = "heading"
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=100, ge=0)
    include_heading_context: bool = True

    @field_validator("chunk_size", "chunk_overlap", mode="before")
    @classmethod
    def _reject_bool_sizes(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError(
                "ingestion.chunking.chunk_size and chunk_overlap must be integers, not bool"
            )
        return value

    @model_validator(mode="after")
    def _validate_overlap(self) -> IngestionChunkingSettings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                "ingestion.chunking.chunk_overlap must be less than ingestion.chunking.chunk_size"
            )
        return self

    def to_chunking_config(self) -> ChunkingConfig:
        """Build ``ChunkingConfig`` from merged YAML + env settings."""
        return ChunkingConfig(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )


class IngestionFetchSettings(BaseModel):
    """Safety and resource limits for fetching ingestion URLs."""

    timeout_seconds: float = Field(default=15.0, gt=0, allow_inf_nan=False)
    max_bytes: int = Field(default=1_048_576, gt=0)
    max_pdf_bytes: int = Field(default=20_971_520, gt=0)
    max_docx_bytes: int = Field(default=20_971_520, gt=0)
    max_url_bytes: int = Field(default=5_242_880, gt=0)
    require_https: bool = True
    url_require_https: bool | None = None
    allowed_hosts: list[str] = Field(default_factory=list)
    url_allowed_hosts: list[str] = Field(default_factory=list)
    allow_private_hosts: list[str] = Field(default_factory=list)
    url_allow_private_hosts: list[str] = Field(default_factory=list)
    allowed_content_types: list[str] = Field(default_factory=list)
    url_max_redirects: int = Field(default=5, ge=0, le=10)
    url_user_agent: NonBlankStr = "FelOpsBot/1.0"


class IngestionPdfSettings(BaseModel):
    """Lightweight CPU PDF parser limits and classification thresholds."""

    max_pages: int = Field(default=50, gt=0)
    max_extracted_chars: int = Field(default=2_000_000, gt=0)
    render_dpi: int = Field(default=150, ge=72, le=300)
    min_digital_chars: int = Field(default=40, ge=0)
    arabic_char_ratio: float = Field(default=0.10, gt=0.0, le=1.0, allow_inf_nan=False)
    arabic_min_chars: int = Field(default=15, ge=1)
    garbled_char_ratio: float = Field(default=0.15, gt=0.0, le=1.0, allow_inf_nan=False)
    scan_image_area_ratio: float = Field(default=0.85, gt=0.0, le=1.0, allow_inf_nan=False)
    scan_max_chars: int = Field(default=80, ge=0)
    min_image_px: int = Field(default=64, ge=1)
    min_image_area_ratio: float = Field(default=0.01, ge=0.0, le=1.0, allow_inf_nan=False)
    max_images_per_page: int = Field(default=5, ge=0)
    max_images_per_doc: int = Field(default=20, ge=0)

    @model_validator(mode="after")
    def _validate_scan_thresholds(self) -> IngestionPdfSettings:
        if self.scan_max_chars < self.min_digital_chars:
            raise ValueError(
                "ingestion.pdf.scan_max_chars must be >= ingestion.pdf.min_digital_chars"
            )
        return self

    def to_pdf_parser_config(self) -> PdfParserConfig:
        """Build ``PdfParserConfig`` from merged YAML + env settings."""
        from felops.adapters.ingestion._pdf_config import PdfParserConfig

        return PdfParserConfig(
            max_pages=self.max_pages,
            max_extracted_chars=self.max_extracted_chars,
            render_dpi=self.render_dpi,
            min_digital_chars=self.min_digital_chars,
            arabic_char_ratio=self.arabic_char_ratio,
            arabic_min_chars=self.arabic_min_chars,
            garbled_char_ratio=self.garbled_char_ratio,
            scan_image_area_ratio=self.scan_image_area_ratio,
            scan_max_chars=self.scan_max_chars,
            min_image_px=self.min_image_px,
            min_image_area_ratio=self.min_image_area_ratio,
            max_images_per_page=self.max_images_per_page,
            max_images_per_doc=self.max_images_per_doc,
        )


class IngestionDocxSettings(BaseModel):
    """Lightweight CPU DOCX parser limits (zip-bomb guards, image filters and caps)."""

    max_extracted_chars: int = Field(default=2_000_000, gt=0)
    max_uncompressed_bytes: int = Field(default=104_857_600, gt=0)
    max_zip_entries: int = Field(default=2000, gt=0)
    max_compression_ratio: float = Field(default=100.0, gt=1.0, allow_inf_nan=False)
    min_text_chars: int = Field(default=40, ge=0)
    min_image_px: int = Field(default=64, ge=1)
    max_image_px: int = Field(default=2048, ge=64)
    max_image_pixels: int = Field(default=50_000_000, gt=0)
    max_images_per_doc: int = Field(default=20, ge=0)

    @model_validator(mode="after")
    def _validate_image_bounds(self) -> IngestionDocxSettings:
        if self.max_image_px < self.min_image_px:
            raise ValueError(
                "ingestion.docx.max_image_px must be >= ingestion.docx.min_image_px"
            )
        return self

    def to_docx_parser_config(self) -> DocxParserConfig:
        """Build ``DocxParserConfig`` from merged YAML + env settings."""
        from felops.adapters.ingestion._docx_config import DocxParserConfig

        return DocxParserConfig(
            max_extracted_chars=self.max_extracted_chars,
            max_uncompressed_bytes=self.max_uncompressed_bytes,
            max_zip_entries=self.max_zip_entries,
            max_compression_ratio=self.max_compression_ratio,
            min_text_chars=self.min_text_chars,
            min_image_px=self.min_image_px,
            max_image_px=self.max_image_px,
            max_image_pixels=self.max_image_pixels,
            max_images_per_doc=self.max_images_per_doc,
        )


class IngestionUrlSettings(BaseModel):
    """Lightweight CPU web URL HTML extraction limits and options."""

    max_extracted_chars: int = Field(default=2_000_000, gt=0)
    max_html_elements: int = Field(default=200_000, gt=0)
    include_tables: bool = True
    include_links: bool = False
    include_images: bool = False
    include_comments: bool = False
    favor_recall: bool = False
    favor_precision: bool = False
    prepend_title: bool = True

    @model_validator(mode="after")
    def _validate_extraction_bias(self) -> IngestionUrlSettings:
        if self.favor_recall and self.favor_precision:
            raise ValueError(
                "ingestion.url.favor_recall and ingestion.url.favor_precision "
                "cannot both be true"
            )
        return self

    def to_url_parser_config(self) -> UrlParserConfig:
        """Build ``UrlParserConfig`` from merged YAML + env settings."""
        from felops.adapters.ingestion._url_config import UrlParserConfig

        return UrlParserConfig(
            max_extracted_chars=self.max_extracted_chars,
            max_html_elements=self.max_html_elements,
            include_tables=self.include_tables,
            include_links=self.include_links,
            include_images=self.include_images,
            include_comments=self.include_comments,
            favor_recall=self.favor_recall,
            favor_precision=self.favor_precision,
            prepend_title=self.prepend_title,
        )


@dataclass(frozen=True, slots=True)
class VisionConfig:
    """Resolved configuration for ``LiteLLMVisionClient``."""

    provider: str
    model: str
    api_key: str = field(repr=False)
    api_base: str | None = None
    timeout: float = 45.0
    max_tokens: int = 2048
    max_concurrency: int = 3

    def to_client_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments suitable for ``LiteLLMVisionClient(**kwargs)``."""
        return {
            "provider": self.provider,
            "model": self.model,
            "api_key": self.api_key,
            "api_base": self.api_base,
            "timeout": self.timeout,
            "max_tokens": self.max_tokens,
            "max_concurrency": self.max_concurrency,
        }


class IngestionVisionSettings(BaseModel):
    """External multimodal vision LLM settings for OCR and image description."""

    provider: OptionalStr = None
    model: OptionalStr = None
    api_key: OptionalSecretStr = None
    api_base: OptionalStr = None
    timeout: float = Field(default=45.0, gt=0, allow_inf_nan=False)
    max_tokens: int = Field(default=2048, gt=0)
    max_concurrency: int = Field(default=3, gt=0)

    @property
    def is_configured(self) -> bool:
        """Return True when any vision credential or endpoint field is set."""
        return any(
            value is not None
            for value in (self.provider, self.model, self.api_key, self.api_base)
        )

    @model_validator(mode="after")
    def _validate_vision_settings(self) -> IngestionVisionSettings:
        if self.api_base is not None:
            parsed = urlsplit(self.api_base)
            if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
                raise ValueError(
                    "ingestion.vision.api_base must be an http:// or https:// URL"
                )
        if not self.is_configured:
            return self
        missing: list[str] = []
        if self.provider is None:
            missing.append("provider")
        if self.model is None:
            missing.append("model")
        if self.api_key is None:
            missing.append("api_key")
        if missing:
            raise ValueError(
                "Partial ingestion.vision configuration is invalid; missing: "
                + ", ".join(missing)
            )
        return self

    def to_vision_config(self) -> VisionConfig:
        """Build ``VisionConfig`` for the configured LiteLLM vision client."""
        raw_api_key = self.api_key.get_secret_value() if self.api_key is not None else None
        if _is_placeholder(raw_api_key):
            raise ValueError("INGESTION__VISION__API_KEY is missing or contains a placeholder")
        if _is_placeholder(self.provider):
            raise ValueError("ingestion.vision.provider is missing or contains a placeholder")
        if _is_placeholder(self.model):
            raise ValueError("ingestion.vision.model is missing or contains a placeholder")
        assert raw_api_key is not None
        assert self.provider is not None
        assert self.model is not None
        return VisionConfig(
            provider=self.provider,
            model=self.model,
            api_key=raw_api_key,
            api_base=self.api_base,
            timeout=self.timeout,
            max_tokens=self.max_tokens,
            max_concurrency=self.max_concurrency,
        )


class IngestionImageStoreSettings(BaseModel):
    """Interim local filesystem store settings for extracted ingestion images."""

    root: NonBlankStr = "data/ingested_images"

    def resolve_root(self) -> Path:
        """Resolve image storage root relative to the project root when needed."""
        root = Path(self.root).expanduser()
        if not root.is_absolute():
            root = resolve_project_root() / root
        return root.resolve()


class IngestionSettings(BaseModel):
    """Ingestion pipeline configuration."""

    chunking: IngestionChunkingSettings = Field(default_factory=IngestionChunkingSettings)
    fetch: IngestionFetchSettings = Field(default_factory=IngestionFetchSettings)
    pdf: IngestionPdfSettings = Field(default_factory=IngestionPdfSettings)
    docx: IngestionDocxSettings = Field(default_factory=IngestionDocxSettings)
    url: IngestionUrlSettings = Field(default_factory=IngestionUrlSettings)
    vision: IngestionVisionSettings = Field(default_factory=IngestionVisionSettings)
    image_store: IngestionImageStoreSettings = Field(
        default_factory=IngestionImageStoreSettings
    )


class LLMSettings(BaseModel):
    """LLM provider defaults (YAML) and API credentials (env)."""

    api_key: OptionalStr = None
    provider: OptionalStr = None
    model: OptionalStr = None
    timeout: float = Field(default=30.0, gt=0, allow_inf_nan=False)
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


class PromptSettings(BaseModel):
    """Prompt store configuration."""

    root: str = "prompts"

    def resolve_root(self) -> Path:
        """Resolve the prompt root relative to the project root when needed."""
        return _resolve_under_project_root(self.root)


class ToolsSettings(BaseModel):
    """Seed catalog and sub-agent manifests for the Tool Registry.

    The catalog file is the seed copy until startup/push sync lands (task 2.10);
    the manifests are versioned with the code (design §4.1 inv. 3).
    """

    catalog_path: NonBlankStr = "fixtures/catalog/catalog.json"
    subagents_dir: NonBlankStr = "config/subagents"
    max_steps: int = Field(default=2, ge=1, le=5)
    approval_ttl_seconds: float = Field(default=86_400.0, gt=0, allow_inf_nan=False)

    def resolve_catalog_path(self) -> Path:
        return _resolve_under_project_root(self.catalog_path)

    def resolve_subagents_dir(self) -> Path:
        return _resolve_under_project_root(self.subagents_dir)


def _resolve_under_project_root(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = resolve_project_root() / path
    return path.resolve()


class AuthSettings(BaseModel):
    """Service-to-service authentication configuration."""

    backend_identity_token: OptionalStr = Field(default=None, repr=False)
    ai_identity_token: OptionalStr = Field(default=None, repr=False)


class BackendSettings(BaseModel):
    """Outbound Backend API configuration and tool-call settings."""

    url: OptionalStr = None
    timeout: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    max_running_polls: int = Field(default=5, ge=0)
    running_poll_interval: float = Field(default=0.5, gt=0, allow_inf_nan=False)
    webhook_timeout: float = Field(default=3.0, gt=0, le=30.0, allow_inf_nan=False)
    webhook_max_attempts: int = Field(default=3, ge=1)
    webhook_retry_interval: float = Field(default=0.25, ge=0, allow_inf_nan=False)

    def to_backend_connector_config(
        self, *, ai_identity_token: str | None
    ) -> BackendConnectorConfig:
        """Build ``BackendConnectorConfig`` from merged YAML + env settings."""
        if _is_placeholder(self.url):
            raise ValueError("BACKEND__URL is missing or contains a placeholder")
        if _is_placeholder(ai_identity_token):
            raise ValueError("AUTH__AI_IDENTITY_TOKEN is missing or contains a placeholder")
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


class DatabaseSettings(BaseModel):
    """Shared async Postgres pool, migration, and checkpointer settings."""

    model_config = ConfigDict(hide_input_in_errors=True)

    url: OptionalSecretStr = None
    checkpointer_backend: Literal["auto", "postgres", "memory"] = "auto"
    min_size: int = Field(default=1, ge=1)
    max_size: int = Field(default=10, ge=1)
    connect_timeout: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    pool_timeout: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    statement_timeout_ms: int = Field(default=30_000, gt=0)
    max_idle: float = Field(default=300.0, gt=0, allow_inf_nan=False)
    max_lifetime: float = Field(default=3600.0, gt=0, allow_inf_nan=False)
    run_migrations_on_startup: bool = True
    setup_checkpointer_on_startup: bool = True

    @model_validator(mode="after")
    def _validate_database_settings(self) -> DatabaseSettings:
        if self.max_size < self.min_size:
            raise ValueError("database.max_size must be >= database.min_size")
        if self.url is not None:
            raw_url = self.url.get_secret_value()
            if not _is_placeholder(raw_url):
                validate_postgres_dsn(raw_url)
        return self

    @property
    def redacted_url(self) -> str | None:
        """Return ``url`` with any password masked, or ``None`` when unset."""
        if self.url is None:
            return None
        return redact_dsn(self.url.get_secret_value())

    def to_postgres_config(self) -> PostgresConfig:
        """Build ``PostgresConfig`` from merged YAML + env settings."""
        raw_url = self.url.get_secret_value() if self.url is not None else None
        if _is_placeholder(raw_url):
            raise ValueError("DATABASE__URL is missing or contains a placeholder")
        assert raw_url is not None
        return PostgresConfig(
            dsn=raw_url,
            min_size=self.min_size,
            max_size=self.max_size,
            connect_timeout=self.connect_timeout,
            pool_timeout=self.pool_timeout,
            statement_timeout_ms=self.statement_timeout_ms,
            max_idle=self.max_idle,
            max_lifetime=self.max_lifetime,
        )


class PlannerSettings(BaseModel):
    """Bounded Planner v0 limits (Design §4.1, ADR-0010)."""

    max_steps: int = Field(default=2, ge=1, le=2)
    plan_timeout_seconds: float = Field(default=15.0, gt=0, allow_inf_nan=False)
    max_duration_seconds: float = Field(default=45.0, gt=0, allow_inf_nan=False)

    @field_validator("max_steps", mode="before")
    @classmethod
    def _reject_bool_max_steps(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("planner.max_steps must be an integer, not bool")
        return value

    @field_validator("plan_timeout_seconds", "max_duration_seconds", mode="before")
    @classmethod
    def _reject_bool_durations(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("planner duration settings must be numbers, not bool")
        return value


class GuardrailsSettings(BaseModel):
    """Deterministic Guardrails v1 toggles, thresholds, and custom rules."""

    model_config = ConfigDict(hide_input_in_errors=True)

    enabled: bool = True
    input_enabled: bool = True
    output_enabled: bool = True
    max_input_chars: int = Field(default=32_000, gt=0)
    max_output_chars: int = Field(default=65_536, gt=0)
    min_letters_for_language_check: int = Field(default=6, ge=1)
    arabic_min_ratio: float = Field(default=0.40, gt=0.0, le=1.0, allow_inf_nan=False)
    english_min_ratio: float = Field(default=0.60, gt=0.0, le=1.0, allow_inf_nan=False)
    unsupported_script_max_ratio: float = Field(
        default=0.15, gt=0.0, le=1.0, allow_inf_nan=False
    )
    extra_injection_patterns: list[str] = Field(default_factory=list)
    forbidden_terms: list[str] = Field(default_factory=list)
    forbidden_patterns: list[str] = Field(default_factory=list)

    @field_validator(
        "max_input_chars",
        "max_output_chars",
        "min_letters_for_language_check",
        mode="before",
    )
    @classmethod
    def _reject_bool_integers(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError(
                "guardrails.max_input_chars, max_output_chars and "
                "min_letters_for_language_check must be integers, not bool"
            )
        return value

    @field_validator(
        "arabic_min_ratio",
        "english_min_ratio",
        "unsupported_script_max_ratio",
        mode="before",
    )
    @classmethod
    def _reject_bool_ratios(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("guardrails ratio settings must be numbers, not bool")
        return value

    @field_validator("extra_injection_patterns", "forbidden_patterns")
    @classmethod
    def _validate_regex_patterns(cls, value: list[str], info: ValidationInfo) -> list[str]:
        field_name = info.field_name or "pattern"
        cleaned: list[str] = []
        for index, pattern in enumerate(value):
            if not pattern.strip():
                raise ValueError(f"guardrails.{field_name}[{index}] must not be blank")
            try:
                re.compile(pattern, re.IGNORECASE)
            except re.error as exc:
                detail = getattr(exc, "msg", "invalid regular expression")
                raise ValueError(
                    f"guardrails.{field_name}[{index}] is not a valid regular "
                    f"expression: {detail}"
                ) from None
            cleaned.append(pattern)
        return cleaned

    @field_validator("forbidden_terms")
    @classmethod
    def _validate_forbidden_terms(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for index, term in enumerate(value):
            stripped = term.strip()
            if not stripped:
                raise ValueError(f"guardrails.forbidden_terms[{index}] must not be blank")
            cleaned.append(stripped)
        return cleaned

    def to_guardrails_config(self) -> GuardrailsConfig:
        """Build ``GuardrailsConfig`` from merged YAML + env settings."""
        from felops.services.guardrails.engine import GuardrailsConfig

        return GuardrailsConfig(
            enabled=self.enabled,
            input_enabled=self.input_enabled,
            output_enabled=self.output_enabled,
            max_input_chars=self.max_input_chars,
            max_output_chars=self.max_output_chars,
            min_letters_for_language_check=self.min_letters_for_language_check,
            arabic_min_ratio=self.arabic_min_ratio,
            english_min_ratio=self.english_min_ratio,
            unsupported_script_max_ratio=self.unsupported_script_max_ratio,
            extra_injection_patterns=tuple(
                re.compile(pattern, re.IGNORECASE) for pattern in self.extra_injection_patterns
            ),
            forbidden_terms=tuple(term.strip() for term in self.forbidden_terms),
            forbidden_patterns=tuple(
                re.compile(pattern, re.IGNORECASE) for pattern in self.forbidden_patterns
            ),
        )


class Settings(BaseSettings):
    """Single source of truth for runtime configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        env_ignore_empty=True,
        extra="ignore",
        hide_input_in_errors=True,
    )

    embedding: EmbeddingSettings
    vector: VectorSettings
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    prompts: PromptSettings = Field(default_factory=PromptSettings)
    tools: ToolsSettings = Field(default_factory=ToolsSettings)
    planner: PlannerSettings = Field(default_factory=PlannerSettings)
    guardrails: GuardrailsSettings = Field(default_factory=GuardrailsSettings)
    auth: AuthSettings = Field(default_factory=AuthSettings)
    backend: BackendSettings = Field(default_factory=BackendSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)

    @model_validator(mode="after")
    def _validate_database_backend(self) -> Settings:
        if self.database.checkpointer_backend == "postgres":
            self.database.to_postgres_config()
        return self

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
