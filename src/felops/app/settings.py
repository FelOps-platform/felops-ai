"""Centralized application settings (§5.2).

Merges configuration from:
1. Explicit constructor arguments (highest priority)
2. OS environment variables using ``__`` nesting (for example ``EMBEDDING__URL``)
3. Local ``.env`` file
4. ``config/default.yaml`` (shared model and store defaults)
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import (
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from felops.adapters.postgres.config import PostgresConfig, redact_dsn, validate_postgres_dsn
from felops.ports.llm import ProviderCaps

if TYPE_CHECKING:
    from pydantic.fields import FieldInfo

    from felops.adapters.connector import BackendConnectorConfig
    from felops.adapters.embedding import TeiConfig
    from felops.adapters.ingestion._docx_config import DocxParserConfig
    from felops.adapters.ingestion._pdf_config import PdfParserConfig
    from felops.adapters.ingestion._url_config import UrlParserConfig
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
    max_steps: int = Field(default=1, ge=1, le=5)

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
            raise ValueError("DATABASE__URL (or DATABASE_URL) is missing or contains a placeholder")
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


def _secret_to_str(value: Any) -> str | None:
    if isinstance(value, SecretStr):
        return value.get_secret_value()
    if isinstance(value, str):
        return value
    return None


class _DatabaseUrlPrioritySource(PydanticBaseSettingsSource):
    """Ensure ``DATABASE__URL`` beats ``DATABASE_URL`` within each settings source."""

    def __init__(self, inner: PydanticBaseSettingsSource) -> None:
        super().__init__(inner.settings_cls, getattr(inner, "_init_state", None))
        self._inner = inner

    def _set_current_state(self, state: dict[str, Any]) -> None:
        super()._set_current_state(state)
        self._inner._set_current_state(state)

    def _set_settings_sources_data(self, states: dict[str, dict[str, Any]]) -> None:
        super()._set_settings_sources_data(states)
        self._inner._set_settings_sources_data(states)

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        return self._inner.get_field_value(field, field_name)

    def field_is_complex(self, field: FieldInfo) -> bool:
        return self._inner.field_is_complex(field)

    def prepare_field_value(
        self, field_name: str, field: FieldInfo, value: Any, value_is_complex: bool
    ) -> Any:
        return self._inner.prepare_field_value(field_name, field, value, value_is_complex)

    def decode_complex_value(self, field_name: str, field: FieldInfo, value: Any) -> Any:
        return self._inner.decode_complex_value(field_name, field, value)

    def __call__(self) -> dict[str, Any]:
        data = dict(self._inner())
        raw_flat = data.pop("database_url", None)
        flat_url = _blank_to_none(raw_flat)
        flat_str = _secret_to_str(flat_url)

        db = data.get("database")
        if isinstance(db, Mapping):
            db_copy = dict(db)
            has_nested_key = "url" in db_copy
            raw_nested = db_copy.get("url")
            nested_url = _blank_to_none(raw_nested)
            nested_str = _secret_to_str(nested_url)
            if flat_url is not None:
                if nested_url is None or (
                    _is_placeholder(nested_str) and not _is_placeholder(flat_str)
                ):
                    db_copy["url"] = flat_url
                    data["database"] = db_copy
            elif has_nested_key and raw_nested is not None and nested_url is None:
                db_copy.pop("url", None)
                if db_copy:
                    data["database"] = db_copy
                else:
                    data.pop("database", None)
        elif isinstance(db, DatabaseSettings):
            if flat_url is not None:
                nested_str = _secret_to_str(db.url)
                if db.url is None or (
                    _is_placeholder(nested_str) and not _is_placeholder(flat_str)
                ):
                    coerced = (
                        flat_url if isinstance(flat_url, SecretStr) else SecretStr(str(flat_url))
                    )
                    data["database"] = DatabaseSettings.model_validate(
                        {**db.model_dump(), "url": coerced}
                    )
        elif db is None and flat_url is not None:
            data["database"] = {"url": flat_url}

        return data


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
    auth: AuthSettings = Field(default_factory=AuthSettings)
    backend: BackendSettings = Field(default_factory=BackendSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    database_url: OptionalSecretStr = Field(
        default=None,
        validation_alias=AliasChoices("database_url", "DATABASE_URL"),
        exclude=True,
        repr=False,
    )

    @model_validator(mode="after")
    def _resolve_database_settings(self) -> Settings:
        if self.database.url is None and self.database_url is not None:
            self.database = DatabaseSettings.model_validate(
                {**self.database.model_dump(), "url": self.database_url}
            )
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
            _DatabaseUrlPrioritySource(sources["init_settings"]),
            _DatabaseUrlPrioritySource(sources["env_settings"]),
            _DatabaseUrlPrioritySource(sources["dotenv_settings"]),
            YamlConfigSettingsSource(settings_cls, yaml_file=resolve_config_path()),
            _DatabaseUrlPrioritySource(sources["file_secret_settings"]),
        )
