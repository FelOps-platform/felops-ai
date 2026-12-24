"""Unit tests for centralized `Settings` (YAML defaults + .env/env `__` overrides)."""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from felops.app.settings import (
    DatabaseSettings,
    EmbeddingSettings,
    IngestionDocxSettings,
    IngestionFetchSettings,
    IngestionImageStoreSettings,
    IngestionPdfSettings,
    IngestionUrlSettings,
    IngestionVisionSettings,
    PlannerSettings,
    Settings,
    VisionConfig,
    redact_dsn,
)
from felops.domain.ingestion import ChunkingConfig
from felops.ports.llm import ProviderCaps

_ENV_PREFIXES = (
    "EMBEDDING__",
    "VECTOR__",
    "INGESTION__",
    "LLM__",
    "PROMPTS__",
    "AUTH__",
    "BACKEND__",
    "TOOLS__",
    "PLANNER__",
    "ROUTER__",
    "DATABASE__",
)


@pytest.fixture(autouse=True)
def _clear_external_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FELOPS_CONFIG_PATH", raising=False)
    for key in list(os.environ):
        if key.startswith(_ENV_PREFIXES):
            monkeypatch.delenv(key, raising=False)


def test_loads_defaults_from_default_yaml() -> None:
    settings = Settings(_env_file=None)

    assert settings.embedding.model_id == "BAAI/bge-m3"
    assert settings.embedding.dim == 1024
    assert settings.embedding.batch_size == 32
    assert settings.embedding.timeout == 30.0
    assert settings.embedding.truncate is True
    assert settings.embedding.url is None

    assert settings.vector.collection_name == "felops_knowledge"
    assert settings.vector.timeout == 60
    assert settings.vector.url is None
    assert settings.vector.api_key is None

    assert settings.llm.provider == "groq"
    assert settings.llm.model == "openai/gpt-oss-20b"
    assert settings.llm.api_key is None
    assert settings.llm.timeout == 30.0
    assert settings.llm.tools is True
    assert settings.llm.json_mode is True
    assert settings.llm.max_ctx == 131_072

    assert settings.prompts.root == "prompts"
    assert settings.prompts.resolve_root() == Path(__file__).resolve().parents[3] / "prompts"

    assert settings.auth.backend_identity_token is None
    assert settings.auth.ai_identity_token is None
    assert settings.backend.url is None
    assert settings.backend.timeout == 10.0
    assert settings.backend.max_running_polls == 5
    assert settings.backend.running_poll_interval == 0.5
    assert settings.backend.webhook_timeout == 3.0
    assert settings.backend.webhook_max_attempts == 3
    assert settings.backend.webhook_retry_interval == 0.25
    assert settings.tools.approval_ttl_seconds == 86_400.0

    assert settings.ingestion.fetch.max_pdf_bytes == 20_971_520
    assert settings.ingestion.fetch.max_docx_bytes == 20_971_520
    assert settings.ingestion.fetch.max_url_bytes == 5_242_880
    assert settings.ingestion.fetch.url_require_https is None
    assert settings.ingestion.fetch.url_allowed_hosts == []
    assert settings.ingestion.fetch.url_allow_private_hosts == []
    assert settings.ingestion.fetch.url_max_redirects == 5
    assert settings.ingestion.fetch.url_user_agent == "FelOpsBot/1.0"
    assert settings.ingestion.pdf.max_pages == 50
    assert settings.ingestion.pdf.max_extracted_chars == 2_000_000
    assert settings.ingestion.pdf.render_dpi == 150
    assert settings.ingestion.docx.max_extracted_chars == 2_000_000
    assert settings.ingestion.docx.max_uncompressed_bytes == 104_857_600
    assert settings.ingestion.docx.max_zip_entries == 2000
    assert settings.ingestion.docx.max_compression_ratio == 100.0
    assert settings.ingestion.docx.min_text_chars == 40
    assert settings.ingestion.docx.min_image_px == 64
    assert settings.ingestion.docx.max_image_px == 2048
    assert settings.ingestion.docx.max_image_pixels == 50_000_000
    assert settings.ingestion.docx.max_images_per_doc == 20
    assert settings.ingestion.url.max_extracted_chars == 2_000_000
    assert settings.ingestion.url.max_html_elements == 200_000
    assert settings.ingestion.url.include_tables is True
    assert settings.ingestion.url.include_links is False
    assert settings.ingestion.url.include_images is False
    assert settings.ingestion.url.include_comments is False
    assert settings.ingestion.url.favor_recall is False
    assert settings.ingestion.url.favor_precision is False
    assert settings.ingestion.url.prepend_title is True
    assert settings.ingestion.vision.api_key is None
    assert settings.ingestion.vision.timeout == 45.0
    assert settings.ingestion.vision.max_concurrency == 3
    assert settings.ingestion.image_store.root == "data/ingested_images"

    assert settings.database.url is None
    assert settings.database.checkpointer_backend == "auto"
    assert settings.database.min_size == 1
    assert settings.database.max_size == 10
    assert settings.database.connect_timeout == 10.0
    assert settings.database.pool_timeout == 10.0
    assert settings.database.statement_timeout_ms == 30_000
    assert settings.database.max_idle == 300.0
    assert settings.database.max_lifetime == 3600.0
    assert settings.database.run_migrations_on_startup is True
    assert settings.database.setup_checkpointer_on_startup is True


def test_dotenv_and_env_override_yaml_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "EMBEDDING__URL=http://localhost:8081\n"
        "EMBEDDING__MODEL_ID=from-dotenv\n"
        "VECTOR__URL=http://localhost:6333\n"
        "VECTOR__API_KEY=dotenv-qdrant-key\n"
        "AUTH__BACKEND_IDENTITY_TOKEN=dotenv-token\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("EMBEDDING__MODEL_ID", "from-os-env")
    monkeypatch.setenv("EMBEDDING__BATCH_SIZE", "16")
    monkeypatch.setenv("VECTOR__COLLECTION_NAME", "custom_collection")
    monkeypatch.setenv("LLM__API_KEY", "test-key")
    monkeypatch.setenv("LLM__PROVIDER", "openai")
    monkeypatch.setenv("LLM__MODEL", "gpt-4o-mini")

    settings = Settings(_env_file=env_file)

    assert settings.embedding.url == "http://localhost:8081"
    assert settings.embedding.model_id == "from-os-env"
    assert settings.embedding.batch_size == 16
    assert settings.vector.url == "http://localhost:6333"
    assert settings.vector.api_key == "dotenv-qdrant-key"
    assert settings.vector.collection_name == "custom_collection"
    assert settings.llm.api_key == "test-key"
    assert settings.llm.provider == "openai"
    assert settings.llm.model == "gpt-4o-mini"
    assert settings.auth.backend_identity_token == "dotenv-token"

    llm_cfg = settings.llm.to_litellm_config()
    assert llm_cfg["provider"] == "openai"
    assert llm_cfg["default_model"] == "gpt-4o-mini"
    assert llm_cfg["api_key"] == "test-key"
    assert llm_cfg["timeout"] == 30.0
    assert llm_cfg["capabilities"] == ProviderCaps(
        tools=True, json_mode=True, max_ctx=131_072
    )

    tei_cfg = settings.embedding.to_tei_config()
    assert tei_cfg.url == "http://localhost:8081"
    assert tei_cfg.model_id == "from-os-env"
    assert tei_cfg.dim == 1024
    assert tei_cfg.batch_size == 16

    qdrant_cfg = settings.vector.to_qdrant_config()
    assert qdrant_cfg.url == "http://localhost:6333"
    assert qdrant_cfg.api_key == "dotenv-qdrant-key"
    assert qdrant_cfg.collection_name == "custom_collection"
    assert qdrant_cfg.timeout == 60


def test_partial_dict_init_merges_with_yaml_defaults() -> None:
    settings = Settings(
        _env_file=None,
        embedding={"url": "http://localhost:8081"},
        vector={"url": "http://localhost:6333"},
    )

    assert settings.embedding.url == "http://localhost:8081"
    assert settings.embedding.model_id == "BAAI/bge-m3"
    assert settings.embedding.dim == 1024
    assert settings.vector.url == "http://localhost:6333"
    assert settings.vector.collection_name == "felops_knowledge"


def test_blank_urls_require_explicit_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING__URL", "   ")
    monkeypatch.setenv("VECTOR__URL", "")

    settings = Settings(_env_file=None)

    with pytest.raises(ValueError, match="EMBEDDING__URL"):
        settings.embedding.to_tei_config()
    with pytest.raises(ValueError, match="VECTOR__URL"):
        settings.vector.to_qdrant_config()


@pytest.mark.parametrize("api_key", [None, "", "   ", "your_api_key_here", "changeme"])
def test_litellm_config_rejects_missing_or_placeholder_api_keys(
    api_key: str | None,
) -> None:
    settings = Settings(_env_file=None, llm={"api_key": api_key})

    with pytest.raises(ValueError, match="LLM__API_KEY"):
        settings.llm.to_litellm_config()


@pytest.mark.parametrize("provider", [None, "", "your_provider_here", "placeholder-provider"])
def test_litellm_config_rejects_missing_or_placeholder_provider(
    provider: str | None,
) -> None:
    settings = Settings(
        _env_file=None,
        llm={"api_key": "test-key", "provider": provider},
    )

    with pytest.raises(ValueError, match="llm.provider"):
        settings.llm.to_litellm_config()


def test_backend_webhook_settings_accept_env_overrides_and_reject_invalid_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BACKEND__WEBHOOK_TIMEOUT", "1.5")
    monkeypatch.setenv("BACKEND__WEBHOOK_MAX_ATTEMPTS", "4")
    monkeypatch.setenv("BACKEND__WEBHOOK_RETRY_INTERVAL", "0")

    settings = Settings(_env_file=None)

    assert settings.backend.webhook_timeout == 1.5
    assert settings.backend.webhook_max_attempts == 4
    assert settings.backend.webhook_retry_interval == 0.0

    with pytest.raises(ValidationError):
        Settings(_env_file=None, backend={"webhook_timeout": 0})
    with pytest.raises(ValidationError):
        Settings(_env_file=None, backend={"webhook_timeout": 31.0})
    with pytest.raises(ValidationError):
        Settings(_env_file=None, backend={"webhook_max_attempts": 0})
    with pytest.raises(ValidationError):
        Settings(_env_file=None, backend={"webhook_retry_interval": -0.1})


def test_empty_env_preserves_yaml_defaults_and_whitespace_normalizes_to_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM__API_KEY", "   ")
    monkeypatch.setenv("LLM__PROVIDER", "")
    monkeypatch.setenv("LLM__MODEL", "   ")
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", "  ")

    settings = Settings(_env_file=None)

    assert settings.llm.api_key is None
    assert settings.llm.provider == "groq"
    assert settings.llm.model is None
    assert settings.auth.backend_identity_token is None
    assert settings.auth.ai_identity_token is None
    assert settings.backend.url is None
    assert settings.backend.timeout == 10.0
    assert settings.backend.max_running_polls == 5
    assert settings.backend.running_poll_interval == 0.5

    assert settings.ingestion.fetch.max_pdf_bytes == 20_971_520
    assert settings.ingestion.fetch.max_docx_bytes == 20_971_520
    assert settings.ingestion.fetch.max_url_bytes == 5_242_880
    assert settings.ingestion.fetch.url_require_https is None
    assert settings.ingestion.fetch.url_allowed_hosts == []
    assert settings.ingestion.fetch.url_allow_private_hosts == []
    assert settings.ingestion.fetch.url_max_redirects == 5
    assert settings.ingestion.fetch.url_user_agent == "FelOpsBot/1.0"
    assert settings.ingestion.pdf.max_pages == 50
    assert settings.ingestion.pdf.max_extracted_chars == 2_000_000
    assert settings.ingestion.pdf.render_dpi == 150
    assert settings.ingestion.docx.max_extracted_chars == 2_000_000
    assert settings.ingestion.docx.max_uncompressed_bytes == 104_857_600
    assert settings.ingestion.docx.max_zip_entries == 2000
    assert settings.ingestion.docx.max_compression_ratio == 100.0
    assert settings.ingestion.docx.min_text_chars == 40
    assert settings.ingestion.docx.min_image_px == 64
    assert settings.ingestion.docx.max_image_px == 2048
    assert settings.ingestion.docx.max_image_pixels == 50_000_000
    assert settings.ingestion.docx.max_images_per_doc == 20
    assert settings.ingestion.url.max_extracted_chars == 2_000_000
    assert settings.ingestion.url.max_html_elements == 200_000
    assert settings.ingestion.url.include_tables is True
    assert settings.ingestion.url.include_links is False
    assert settings.ingestion.url.include_images is False
    assert settings.ingestion.url.include_comments is False
    assert settings.ingestion.url.favor_recall is False
    assert settings.ingestion.url.favor_precision is False
    assert settings.ingestion.url.prepend_title is True
    assert settings.ingestion.vision.api_key is None
    assert settings.ingestion.vision.timeout == 45.0
    assert settings.ingestion.vision.max_concurrency == 3
    assert settings.ingestion.image_store.root == "data/ingested_images"

    assert settings.database.url is None
    assert settings.database.checkpointer_backend == "auto"
    assert settings.database.min_size == 1
    assert settings.database.max_size == 10
    assert settings.database.connect_timeout == 10.0
    assert settings.database.pool_timeout == 10.0
    assert settings.database.statement_timeout_ms == 30_000
    assert settings.database.max_idle == 300.0
    assert settings.database.max_lifetime == 3600.0
    assert settings.database.run_migrations_on_startup is True
    assert settings.database.setup_checkpointer_on_startup is True


def test_prompts_resolve_root_supports_absolute_and_repo_relative_paths(
    tmp_path: Path,
) -> None:
    relative = Settings(_env_file=None, prompts={"root": "custom-prompts"})
    absolute = Settings(_env_file=None, prompts={"root": str(tmp_path)})

    assert relative.prompts.resolve_root() == (
        Path(__file__).resolve().parents[3] / "custom-prompts"
    )
    assert absolute.prompts.resolve_root() == tmp_path.resolve()


def test_felops_config_path_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom_yaml = tmp_path / "custom.yaml"
    custom_yaml.write_text(
        "embedding:\n"
        "  model_id: custom/model\n"
        "  dim: 512\n"
        "  batch_size: 8\n"
        "  timeout: 12.5\n"
        "  truncate: false\n"
        "vector:\n"
        "  collection_name: custom_yaml_collection\n"
        "  timeout: 15\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("FELOPS_CONFIG_PATH", str(custom_yaml))

    settings = Settings(_env_file=None)

    assert settings.embedding.model_id == "custom/model"
    assert settings.embedding.dim == 512
    assert settings.embedding.batch_size == 8
    assert settings.embedding.timeout == 12.5
    assert settings.embedding.truncate is False
    assert settings.vector.collection_name == "custom_yaml_collection"
    assert settings.vector.timeout == 15
    assert settings.prompts.resolve_root() == Path(__file__).resolve().parents[3] / "prompts"


def test_legacy_flat_env_names_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_URL", "http://legacy-tei:80")
    monkeypatch.setenv("QDRANT_URL", "http://legacy-qdrant:6333")
    monkeypatch.setenv("QDRANT_API_KEY", "legacy-qdrant-key")
    monkeypatch.setenv("API_KEY", "legacy-llm-key")
    monkeypatch.setenv("BACKEND_IDENTITY_TOKEN", "legacy-token")

    settings = Settings(_env_file=None)

    assert settings.embedding.url is None
    assert settings.vector.url is None
    assert settings.vector.api_key is None
    assert settings.llm.api_key is None
    assert settings.auth.backend_identity_token is None
    assert settings.auth.ai_identity_token is None
    assert settings.backend.url is None
    assert settings.backend.timeout == 10.0
    assert settings.backend.max_running_polls == 5
    assert settings.backend.running_poll_interval == 0.5

    assert settings.ingestion.fetch.max_pdf_bytes == 20_971_520
    assert settings.ingestion.fetch.max_docx_bytes == 20_971_520
    assert settings.ingestion.fetch.max_url_bytes == 5_242_880
    assert settings.ingestion.fetch.url_require_https is None
    assert settings.ingestion.fetch.url_allowed_hosts == []
    assert settings.ingestion.fetch.url_allow_private_hosts == []
    assert settings.ingestion.fetch.url_max_redirects == 5
    assert settings.ingestion.fetch.url_user_agent == "FelOpsBot/1.0"
    assert settings.ingestion.pdf.max_pages == 50
    assert settings.ingestion.pdf.max_extracted_chars == 2_000_000
    assert settings.ingestion.pdf.render_dpi == 150
    assert settings.ingestion.docx.max_extracted_chars == 2_000_000
    assert settings.ingestion.docx.max_uncompressed_bytes == 104_857_600
    assert settings.ingestion.docx.max_zip_entries == 2000
    assert settings.ingestion.docx.max_compression_ratio == 100.0
    assert settings.ingestion.docx.min_text_chars == 40
    assert settings.ingestion.docx.min_image_px == 64
    assert settings.ingestion.docx.max_image_px == 2048
    assert settings.ingestion.docx.max_image_pixels == 50_000_000
    assert settings.ingestion.docx.max_images_per_doc == 20
    assert settings.ingestion.url.max_extracted_chars == 2_000_000
    assert settings.ingestion.url.max_html_elements == 200_000
    assert settings.ingestion.url.include_tables is True
    assert settings.ingestion.url.include_links is False
    assert settings.ingestion.url.include_images is False
    assert settings.ingestion.url.include_comments is False
    assert settings.ingestion.url.favor_recall is False
    assert settings.ingestion.url.favor_precision is False
    assert settings.ingestion.url.prepend_title is True
    assert settings.ingestion.vision.api_key is None
    assert settings.ingestion.vision.timeout == 45.0
    assert settings.ingestion.vision.max_concurrency == 3
    assert settings.ingestion.image_store.root == "data/ingested_images"

    assert settings.database.url is None
    assert settings.database.checkpointer_backend == "auto"
    assert settings.database.min_size == 1
    assert settings.database.max_size == 10
    assert settings.database.connect_timeout == 10.0
    assert settings.database.pool_timeout == 10.0
    assert settings.database.statement_timeout_ms == 30_000
    assert settings.database.max_idle == 300.0
    assert settings.database.max_lifetime == 3600.0
    assert settings.database.run_migrations_on_startup is True
    assert settings.database.setup_checkpointer_on_startup is True


def test_ingestion_fetch_nested_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INGESTION__FETCH__REQUIRE_HTTPS", "false")
    monkeypatch.setenv("INGESTION__FETCH__ALLOWED_HOSTS", '["mock-backend", "docs.example"]')

    settings = Settings(_env_file=None)

    assert settings.ingestion.fetch.require_https is False
    assert settings.ingestion.fetch.allowed_hosts == ["mock-backend", "docs.example"]


@pytest.mark.parametrize(
    ("env_key", "env_val"),
    [
        ("EMBEDDING__MODEL_ID", "   "),
        ("VECTOR__COLLECTION_NAME", "   "),
    ],
)
def test_blank_required_string_fields_are_rejected(
    monkeypatch: pytest.MonkeyPatch, env_key: str, env_val: str
) -> None:
    monkeypatch.setenv(env_key, env_val)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_backend_connector_config_from_env_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BACKEND__URL", "http://mock-backend:8080")
    monkeypatch.setenv("BACKEND__TIMEOUT", "7.5")
    monkeypatch.setenv("BACKEND__MAX_RUNNING_POLLS", "5")
    monkeypatch.setenv("BACKEND__RUNNING_POLL_INTERVAL", "0.5")
    monkeypatch.setenv("AUTH__AI_IDENTITY_TOKEN", "dev_ai_token")
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", "dev_backend_token")

    settings = Settings(_env_file=None)
    cfg = settings.backend.to_backend_connector_config(
        ai_identity_token=settings.auth.ai_identity_token
    )

    assert cfg.url == "http://mock-backend:8080"
    assert cfg.ai_identity_token == "dev_ai_token"
    assert cfg.timeout == 7.5
    assert cfg.max_running_polls == 5
    assert cfg.running_poll_interval == 0.5
    assert settings.auth.backend_identity_token == "dev_backend_token"


@pytest.mark.parametrize("token", [None, "", "   ", "placeholder", "your_token_here"])
def test_backend_connector_config_rejects_missing_or_placeholder_ai_token(
    token: str | None,
) -> None:
    settings = Settings(_env_file=None, backend={"url": "http://mock-backend:8080"})

    with pytest.raises(ValueError, match="AUTH__AI_IDENTITY_TOKEN"):
        settings.backend.to_backend_connector_config(ai_identity_token=token)


def test_backend_connector_config_rejects_missing_url() -> None:
    settings = Settings(_env_file=None)

    assert settings.backend.timeout == 10.0
    assert settings.backend.max_running_polls == 5
    assert settings.backend.running_poll_interval == 0.5
    with pytest.raises(ValueError, match="BACKEND__URL"):
        settings.backend.to_backend_connector_config(ai_identity_token="dev_ai_token")


def test_ingestion_pdf_vision_and_image_store_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("INGESTION__FETCH__MAX_PDF_BYTES", "10485760")
    monkeypatch.setenv("INGESTION__FETCH__MAX_DOCX_BYTES", "8388608")
    monkeypatch.setenv("INGESTION__PDF__MAX_PAGES", "25")
    monkeypatch.setenv("INGESTION__DOCX__MAX_IMAGES_PER_DOC", "12")
    monkeypatch.setenv("INGESTION__VISION__PROVIDER", "gemini")
    monkeypatch.setenv("INGESTION__VISION__MODEL", "gemini-2.5-flash-lite")
    monkeypatch.setenv("INGESTION__VISION__API_KEY", "vision-secret")
    monkeypatch.setenv("INGESTION__IMAGE_STORE__ROOT", str(tmp_path / "imgs"))

    settings = Settings(_env_file=None)
    assert settings.ingestion.fetch.max_pdf_bytes == 10_485_760
    assert settings.ingestion.fetch.max_docx_bytes == 8_388_608
    assert settings.ingestion.pdf.max_pages == 25
    assert settings.ingestion.docx.max_images_per_doc == 12
    assert settings.ingestion.docx.to_docx_parser_config().max_images_per_doc == 12
    assert settings.ingestion.image_store.resolve_root() == (tmp_path / "imgs").resolve()

    vision_cfg = settings.ingestion.vision.to_vision_config()
    assert isinstance(vision_cfg, VisionConfig)
    assert vision_cfg.provider == "gemini"
    assert vision_cfg.model == "gemini-2.5-flash-lite"
    assert vision_cfg.api_key == "vision-secret"
    assert vision_cfg.max_concurrency == 3
    assert vision_cfg.to_client_kwargs()["api_key"] == "vision-secret"

    placeholder = Settings(
        _env_file=None,
        ingestion={
            "vision": {
                "provider": "gemini",
                "model": "gemini-2.5-flash-lite",
                "api_key": "changeme",
            }
        },
    )
    with pytest.raises(ValueError, match="INGESTION__VISION__API_KEY"):
        placeholder.ingestion.vision.to_vision_config()


def test_vision_api_key_is_secret_str_and_never_leaks_on_serialization() -> None:
    settings = Settings(
        _env_file=None,
        ingestion={
            "vision": {
                "provider": "gemini",
                "model": "gemini-2.5-flash-lite",
                "api_key": "super-secret-vision-key",
            }
        },
    )
    assert isinstance(settings.ingestion.vision.api_key, SecretStr)
    assert "super-secret-vision-key" not in repr(settings.ingestion.vision)
    assert "super-secret-vision-key" not in str(settings.model_dump())
    assert "super-secret-vision-key" not in settings.model_dump_json()

    vision_cfg = settings.ingestion.vision.to_vision_config()
    assert "super-secret-vision-key" not in repr(vision_cfg)


@pytest.mark.parametrize("bad_float", [math.inf, -math.inf, math.nan])
def test_non_finite_floats_are_rejected_for_timeouts_and_ratios(bad_float: float) -> None:
    with pytest.raises(ValidationError):
        EmbeddingSettings(model_id="BAAI/bge-m3", dim=1024, batch_size=32, timeout=bad_float)
    with pytest.raises(ValidationError):
        IngestionFetchSettings(timeout_seconds=bad_float)
    with pytest.raises(ValidationError):
        IngestionVisionSettings(timeout=bad_float)
    with pytest.raises(ValidationError):
        IngestionPdfSettings(arabic_char_ratio=bad_float)
    with pytest.raises(ValidationError):
        IngestionDocxSettings(max_compression_ratio=bad_float)


@pytest.mark.parametrize(
    "vision_kwargs",
    [
        {"provider": "gemini"},
        {"provider": "gemini", "api_key": "vision-secret"},
        {"api_base": "https://vision.example/v1"},
        {"api_key": "changeme"},
    ],
)
def test_partial_vision_configuration_fails_fast(vision_kwargs: dict[str, str]) -> None:
    with pytest.raises(ValidationError, match="Partial ingestion.vision configuration"):
        Settings(_env_file=None, ingestion={"vision": vision_kwargs})


@pytest.mark.parametrize("bad_api_base", ["ftp://vision.example", "http://", "not-a-url"])
def test_vision_api_base_requires_http_or_https_url(bad_api_base: str) -> None:
    with pytest.raises(ValidationError, match="api_base"):
        Settings(
            _env_file=None,
            ingestion={
                "vision": {
                    "provider": "openai",
                    "model": "gpt-4o-mini",
                    "api_key": "real-key",
                    "api_base": bad_api_base,
                }
            },
        )


def test_vision_api_base_accepts_https_url() -> None:
    settings = Settings(
        _env_file=None,
        ingestion={
            "vision": {
                "provider": "openai",
                "model": "gpt-4o-mini",
                "api_key": "real-key",
                "api_base": "https://vision.example/v1",
            }
        },
    )
    assert settings.ingestion.vision.is_configured is True
    assert settings.ingestion.vision.to_vision_config().api_base == "https://vision.example/v1"


def test_ingestion_pdf_settings_validate_scan_bounds_and_round_trip() -> None:
    with pytest.raises(ValidationError, match="scan_max_chars"):
        IngestionPdfSettings(min_digital_chars=100, scan_max_chars=50)

    pdf_settings = IngestionPdfSettings(
        max_pages=12,
        max_extracted_chars=500_000,
        render_dpi=200,
        min_digital_chars=30,
        arabic_char_ratio=0.2,
        arabic_min_chars=10,
        garbled_char_ratio=0.25,
        scan_image_area_ratio=0.75,
        scan_max_chars=60,
        min_image_px=96,
        min_image_area_ratio=0.02,
        max_images_per_page=3,
        max_images_per_doc=9,
    )
    cfg = pdf_settings.to_pdf_parser_config()
    assert cfg.max_pages == 12
    assert cfg.max_extracted_chars == 500_000
    assert cfg.render_dpi == 200
    assert cfg.min_digital_chars == 30
    assert cfg.arabic_char_ratio == 0.2
    assert cfg.arabic_min_chars == 10
    assert cfg.garbled_char_ratio == 0.25
    assert cfg.scan_image_area_ratio == 0.75
    assert cfg.scan_max_chars == 60
    assert cfg.min_image_px == 96
    assert cfg.min_image_area_ratio == 0.02
    assert cfg.max_images_per_page == 3
    assert cfg.max_images_per_doc == 9


def test_ingestion_docx_settings_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INGESTION__FETCH__MAX_DOCX_BYTES", "5242880")
    monkeypatch.setenv("INGESTION__DOCX__MAX_EXTRACTED_CHARS", "750000")
    monkeypatch.setenv("INGESTION__DOCX__MAX_UNCOMPRESSED_BYTES", "52428800")
    monkeypatch.setenv("INGESTION__DOCX__MAX_ZIP_ENTRIES", "500")
    monkeypatch.setenv("INGESTION__DOCX__MAX_COMPRESSION_RATIO", "45.5")
    monkeypatch.setenv("INGESTION__DOCX__MIN_TEXT_CHARS", "25")
    monkeypatch.setenv("INGESTION__DOCX__MIN_IMAGE_PX", "128")
    monkeypatch.setenv("INGESTION__DOCX__MAX_IMAGE_PX", "1024")
    monkeypatch.setenv("INGESTION__DOCX__MAX_IMAGE_PIXELS", "10000000")
    monkeypatch.setenv("INGESTION__DOCX__MAX_IMAGES_PER_DOC", "7")

    settings = Settings(_env_file=None)

    assert settings.ingestion.fetch.max_docx_bytes == 5_242_880
    assert settings.ingestion.docx.max_extracted_chars == 750_000
    assert settings.ingestion.docx.max_uncompressed_bytes == 52_428_800
    assert settings.ingestion.docx.max_zip_entries == 500
    assert settings.ingestion.docx.max_compression_ratio == 45.5
    assert settings.ingestion.docx.min_text_chars == 25
    assert settings.ingestion.docx.min_image_px == 128
    assert settings.ingestion.docx.max_image_px == 1024
    assert settings.ingestion.docx.max_image_pixels == 10_000_000
    assert settings.ingestion.docx.max_images_per_doc == 7


def test_ingestion_docx_settings_validate_bounds_and_round_trip() -> None:
    with pytest.raises(ValidationError):
        IngestionDocxSettings(max_uncompressed_bytes=0)
    with pytest.raises(ValidationError, match="max_image_px"):
        IngestionDocxSettings(min_image_px=512, max_image_px=256)
    for bad_ratio in (0.0, -1.0, 1.0):
        with pytest.raises(ValidationError):
            IngestionDocxSettings(max_compression_ratio=bad_ratio)

    docx_settings = IngestionDocxSettings(
        max_extracted_chars=600_000,
        max_uncompressed_bytes=40_000_000,
        max_zip_entries=400,
        max_compression_ratio=25.0,
        min_text_chars=20,
        min_image_px=96,
        max_image_px=1536,
        max_image_pixels=12_000_000,
        max_images_per_doc=8,
    )
    cfg = docx_settings.to_docx_parser_config()
    assert cfg.max_extracted_chars == 600_000
    assert cfg.max_uncompressed_bytes == 40_000_000
    assert cfg.max_zip_entries == 400
    assert cfg.max_compression_ratio == 25.0
    assert cfg.min_text_chars == 20
    assert cfg.min_image_px == 96
    assert cfg.max_image_px == 1536
    assert cfg.max_image_pixels == 12_000_000
    assert cfg.max_images_per_doc == 8


def test_ingestion_image_store_resolve_root_resolves_relative_path(tmp_path: Path) -> None:
    rel = IngestionImageStoreSettings(root="custom-images")
    abs_path = IngestionImageStoreSettings(root=str(tmp_path / "abs-images"))

    assert rel.resolve_root() == (Path(__file__).resolve().parents[3] / "custom-images").resolve()
    assert abs_path.resolve_root() == (tmp_path / "abs-images").resolve()


def test_tools_settings_defaults_and_env_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    defaults = Settings(_env_file=None)
    root = Path(__file__).resolve().parents[3]
    assert defaults.tools.catalog_path == "fixtures/catalog/catalog.json"
    assert defaults.tools.subagents_dir == "config/subagents"
    assert defaults.tools.max_steps == 2
    assert defaults.tools.resolve_catalog_path() == (
        root / "fixtures/catalog/catalog.json"
    ).resolve()
    assert defaults.tools.resolve_subagents_dir() == (root / "config/subagents").resolve()

    custom_catalog = tmp_path / "cat.json"
    monkeypatch.setenv("TOOLS__CATALOG_PATH", str(custom_catalog))
    monkeypatch.setenv("TOOLS__MAX_STEPS", "4")
    overridden = Settings(_env_file=None)
    assert overridden.tools.resolve_catalog_path() == custom_catalog.resolve()
    assert overridden.tools.max_steps == 4


@pytest.mark.parametrize("bad_ttl", ["0", "-1", "nan", "inf", "-inf"])
def test_tools_approval_ttl_env_override_and_validation(
    monkeypatch: pytest.MonkeyPatch, bad_ttl: str
) -> None:
    monkeypatch.setenv("TOOLS__APPROVAL_TTL_SECONDS", "3600")
    assert Settings(_env_file=None).tools.approval_ttl_seconds == 3600.0

    monkeypatch.setenv("TOOLS__APPROVAL_TTL_SECONDS", bad_ttl)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_planner_settings_defaults_and_env_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defaults = Settings(_env_file=None)
    assert defaults.planner.max_steps == 2
    assert defaults.planner.plan_timeout_seconds == 15.0
    assert defaults.planner.max_duration_seconds == 45.0

    monkeypatch.setenv("PLANNER__MAX_STEPS", "1")
    monkeypatch.setenv("PLANNER__PLAN_TIMEOUT_SECONDS", "5.5")
    monkeypatch.setenv("PLANNER__MAX_DURATION_SECONDS", "30.0")
    overridden = Settings(_env_file=None)
    assert overridden.planner.max_steps == 1
    assert overridden.planner.plan_timeout_seconds == 5.5
    assert overridden.planner.max_duration_seconds == 30.0


@pytest.mark.parametrize("bad_steps", [0, 3, -1])
def test_planner_settings_reject_out_of_range_max_steps(bad_steps: int) -> None:
    with pytest.raises(ValidationError, match="max_steps"):
        PlannerSettings(max_steps=bad_steps)


def test_planner_settings_reject_bool_max_steps() -> None:
    with pytest.raises(ValidationError, match="max_steps"):
        PlannerSettings(max_steps=True)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_bool", [True, False])
def test_planner_settings_reject_bool_durations(bad_bool: bool) -> None:
    with pytest.raises(ValidationError):
        PlannerSettings(plan_timeout_seconds=bad_bool)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        PlannerSettings(max_duration_seconds=bad_bool)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_float", [0.0, -1.0, math.nan, math.inf, -math.inf])
def test_planner_settings_reject_non_finite_or_non_positive_timeouts(
    bad_float: float,
) -> None:
    with pytest.raises(ValidationError):
        PlannerSettings(plan_timeout_seconds=bad_float)
    with pytest.raises(ValidationError):
        PlannerSettings(max_duration_seconds=bad_float)


@pytest.mark.parametrize("bad_value", ["0", "-1", "nan", "inf"])
def test_planner_settings_env_validation(
    monkeypatch: pytest.MonkeyPatch, bad_value: str
) -> None:
    monkeypatch.setenv("PLANNER__PLAN_TIMEOUT_SECONDS", bad_value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)

    monkeypatch.delenv("PLANNER__PLAN_TIMEOUT_SECONDS")
    monkeypatch.setenv("PLANNER__MAX_DURATION_SECONDS", bad_value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)

    monkeypatch.delenv("PLANNER__MAX_DURATION_SECONDS")
    monkeypatch.setenv("PLANNER__MAX_STEPS", "3")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_ingestion_url_settings_env_overrides_and_round_trip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from felops.adapters.ingestion._url_config import UrlParserConfig

    monkeypatch.setenv("INGESTION__FETCH__MAX_URL_BYTES", "1048576")
    monkeypatch.setenv("INGESTION__FETCH__URL_REQUIRE_HTTPS", "false")
    monkeypatch.setenv("INGESTION__FETCH__URL_ALLOWED_HOSTS", '["docs.example"]')
    monkeypatch.setenv("INGESTION__FETCH__URL_ALLOW_PRIVATE_HOSTS", '["mock-backend"]')
    monkeypatch.setenv("INGESTION__FETCH__URL_MAX_REDIRECTS", "3")
    monkeypatch.setenv("INGESTION__FETCH__URL_USER_AGENT", "TestCrawler/1.0")
    monkeypatch.setenv("INGESTION__URL__MAX_EXTRACTED_CHARS", "500000")
    monkeypatch.setenv("INGESTION__URL__MAX_HTML_ELEMENTS", "50000")
    monkeypatch.setenv("INGESTION__URL__INCLUDE_TABLES", "false")
    monkeypatch.setenv("INGESTION__URL__INCLUDE_LINKS", "true")
    monkeypatch.setenv("INGESTION__URL__INCLUDE_IMAGES", "true")
    monkeypatch.setenv("INGESTION__URL__INCLUDE_COMMENTS", "true")
    monkeypatch.setenv("INGESTION__URL__FAVOR_RECALL", "true")
    monkeypatch.setenv("INGESTION__URL__PREPEND_TITLE", "false")

    settings = Settings(_env_file=None)
    assert settings.ingestion.fetch.max_url_bytes == 1_048_576
    assert settings.ingestion.fetch.url_require_https is False
    assert settings.ingestion.fetch.url_allowed_hosts == ["docs.example"]
    assert settings.ingestion.fetch.url_allow_private_hosts == ["mock-backend"]
    assert settings.ingestion.fetch.url_max_redirects == 3
    assert settings.ingestion.fetch.url_user_agent == "TestCrawler/1.0"

    cfg = settings.ingestion.url.to_url_parser_config()
    assert cfg == UrlParserConfig(
        max_extracted_chars=500_000,
        max_html_elements=50_000,
        include_tables=False,
        include_links=True,
        include_images=True,
        include_comments=True,
        favor_recall=True,
        favor_precision=False,
        prepend_title=False,
    )

    with pytest.raises(ValidationError, match="favor_recall"):
        IngestionUrlSettings(favor_recall=True, favor_precision=True)
    with pytest.raises(ValidationError):
        IngestionFetchSettings(url_max_redirects=11)
    with pytest.raises(ValidationError):
        IngestionFetchSettings(url_user_agent="   ")
    with pytest.raises(ValueError, match="max_extracted_chars"):
        UrlParserConfig(max_extracted_chars=True)
    with pytest.raises(ValueError, match="max_html_elements"):
        UrlParserConfig(max_html_elements=0)
    with pytest.raises(ValueError, match="favor_recall"):
        UrlParserConfig(favor_recall=True, favor_precision=True)


def test_database_settings_defaults_without_yaml_section() -> None:
    settings = Settings(_env_file=None)

    assert settings.database.url is None
    assert settings.database.redacted_url is None
    assert settings.database.checkpointer_backend == "auto"
    assert settings.database.min_size == 1
    assert settings.database.max_size == 10
    assert settings.database.connect_timeout == 10.0
    assert settings.database.pool_timeout == 10.0
    assert settings.database.statement_timeout_ms == 30_000
    assert settings.database.max_idle == 300.0
    assert settings.database.max_lifetime == 3600.0
    assert settings.database.run_migrations_on_startup is True
    assert settings.database.setup_checkpointer_on_startup is True


def test_database_url_precedence_and_dotenv_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DATABASE_URL=postgresql://ignored_flat:pw1@db:5432/app\n"
        "DATABASE__URL=postgresql://dotenv_nested:pw2@db:5432/app\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    # _env_file=None stays hermetic even when .env sits in cwd.
    hermetic = Settings(_env_file=None)
    assert hermetic.database.url is None

    # .env loads DATABASE__URL and ignores flat DATABASE_URL.
    from_dotenv = Settings(_env_file=env_file)
    assert from_dotenv.database.url is not None
    assert from_dotenv.database.url.get_secret_value() == "postgresql://dotenv_nested:pw2@db:5432/app"

    # Flat OS DATABASE_URL is ignored; only nested DATABASE__URL is read.
    monkeypatch.setenv("DATABASE_URL", "postgresql://ignored_os_flat:pw3@db:5432/app")
    flat_ignored = Settings(_env_file=None)
    assert flat_ignored.database.url is None

    # OS env DATABASE__URL overrides .env DATABASE__URL and flat DATABASE_URL.
    monkeypatch.setenv("DATABASE__URL", "postgresql://os_nested:pw4@postgres:5432/app")
    nested_wins = Settings(_env_file=env_file)
    assert nested_wins.database.url is not None
    assert nested_wins.database.url.get_secret_value() == "postgresql://os_nested:pw4@postgres:5432/app"

    # Explicit constructor argument beats OS env and .env.
    explicit = Settings(
        _env_file=env_file,
        database={"url": "postgresql://explicit:pw5@db:5432/app"},
    )
    assert explicit.database.url is not None
    assert explicit.database.url.get_secret_value() == "postgresql://explicit:pw5@db:5432/app"


@pytest.mark.parametrize("url", [None, "", "   ", "placeholder", "changeme", "your_url_here"])
def test_database_postgres_backend_rejects_missing_or_placeholder_url(
    url: str | None,
) -> None:
    with pytest.raises(ValidationError, match="DATABASE__URL"):
        Settings(
            _env_file=None,
            database={"url": url, "checkpointer_backend": "postgres"},
        )


@pytest.mark.parametrize(
    "bad_url",
    [
        "mysql://user:SUPER_SECRET_PW@localhost:5432/felops",
        "http://user:SUPER_SECRET_PW@localhost:5432/felops",
        "postgresql://user:SUPER_SECRET_PW@/felops",
        "postgresql://user:SUPER_SECRET_PW@localhost:0/felops",
        "postgresql://user:SUPER_SECRET_PW@localhost:notaport/felops",
    ],
)
def test_database_url_validation_rejects_invalid_dsn_without_leaking_password(
    bad_url: str,
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None, database={"url": bad_url})
    assert "SUPER_SECRET_PW" not in str(exc_info.value)


def test_database_settings_bounds_and_to_postgres_config() -> None:
    with pytest.raises(ValidationError, match="max_size"):
        DatabaseSettings(min_size=8, max_size=4)

    for bad_float in (math.inf, -math.inf, math.nan, 0.0, -1.0):
        with pytest.raises(ValidationError):
            DatabaseSettings(connect_timeout=bad_float)
        with pytest.raises(ValidationError):
            DatabaseSettings(pool_timeout=bad_float)
        with pytest.raises(ValidationError):
            DatabaseSettings(max_idle=bad_float)
        with pytest.raises(ValidationError):
            DatabaseSettings(max_lifetime=bad_float)

    db_settings = DatabaseSettings(
        url="postgresql://felops:SUPER_SECRET_PW@db.internal:5432/felops",
        checkpointer_backend="postgres",
        min_size=2,
        max_size=12,
        connect_timeout=5.5,
        pool_timeout=7.5,
        statement_timeout_ms=15_000,
        max_idle=120.0,
        max_lifetime=1800.0,
        run_migrations_on_startup=False,
        setup_checkpointer_on_startup=False,
    )
    cfg = db_settings.to_postgres_config()
    assert cfg.dsn == "postgresql://felops:SUPER_SECRET_PW@db.internal:5432/felops"
    assert cfg.redacted_dsn == "postgresql://felops:***@db.internal:5432/felops"
    assert cfg.min_size == 2
    assert cfg.max_size == 12
    assert cfg.connect_timeout == 5.5
    assert cfg.pool_timeout == 7.5
    assert cfg.statement_timeout_ms == 15_000
    assert cfg.max_idle == 120.0
    assert cfg.max_lifetime == 1800.0


@pytest.mark.parametrize(
    ("raw_dsn", "expected"),
    [
        (
            "postgresql://user:SUPER_SECRET_PW@db.internal:5432/felops?sslmode=require",
            "postgresql://user:***@db.internal:5432/felops?sslmode=require",
        ),
        (
            "postgresql://user@db.internal:5432/felops",
            "postgresql://user@db.internal:5432/felops",
        ),
        (
            "postgresql://user:@db.internal:5432/felops",
            "postgresql://user:***@db.internal:5432/felops",
        ),
        (
            "postgresql://:SUPER_SECRET_PW@db.internal:5432/felops",
            "postgresql://:***@db.internal:5432/felops",
        ),
        (
            "postgresql://user:SUPER_SECRET_PW@[::1]:5432/felops",
            "postgresql://user:***@[::1]:5432/felops",
        ),
        (
            "postgresql://user@db.internal:5432/felops?sslmode=require&password=SUPER_SECRET_PW",
            "postgresql://user@db.internal:5432/felops?sslmode=require&password=***",
        ),
        (
            "postgresql://user@db.internal:5432/felops?sslmode=require&sslpassword=SUPER_SECRET_PW",
            "postgresql://user@db.internal:5432/felops?sslmode=require&sslpassword=***",
        ),
        (
            "postgresql://user@db.internal:5432/felops?SSLPassword=SUPER_SECRET_PW",
            "postgresql://user@db.internal:5432/felops?SSLPassword=***",
        ),
        ("not a dsn", "<invalid-dsn>"),
        ("", "<invalid-dsn>"),
        ("   ", "<invalid-dsn>"),
        ("postgresql://user:SUPER_SECRET_PW@host:badport/felops", "<invalid-dsn>"),
        ("postgresql:///felops", "<invalid-dsn>"),
    ],
)
def test_redact_dsn_cases(raw_dsn: str, expected: str) -> None:
    assert redact_dsn(raw_dsn) == expected


def test_database_url_is_secret_str_and_never_leaks_on_serialization() -> None:
    settings = Settings(
        _env_file=None,
        database={"url": "postgresql://felops:SUPER_SECRET_PW@db.internal:5432/felops"},
    )
    assert isinstance(settings.database.url, SecretStr)
    assert settings.database.redacted_url == "postgresql://felops:***@db.internal:5432/felops"
    assert "SUPER_SECRET_PW" not in repr(settings)
    assert "SUPER_SECRET_PW" not in repr(settings.database)
    assert "SUPER_SECRET_PW" not in str(settings.model_dump())
    assert "SUPER_SECRET_PW" not in settings.model_dump_json()


def test_database_yaml_overrides_are_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom_yaml = tmp_path / "database_custom.yaml"
    custom_yaml.write_text(
        "embedding:\n"
        "  model_id: BAAI/bge-m3\n"
        "  dim: 1024\n"
        "  batch_size: 32\n"
        "  timeout: 30.0\n"
        "  truncate: true\n"
        "vector:\n"
        "  collection_name: felops_knowledge\n"
        "  timeout: 60\n"
        "database:\n"
        "  checkpointer_backend: memory\n"
        "  min_size: 2\n"
        "  max_size: 20\n"
        "  connect_timeout: 5.5\n"
        "  pool_timeout: 7.5\n"
        "  statement_timeout_ms: 15000\n"
        "  max_idle: 120.0\n"
        "  max_lifetime: 1800.0\n"
        "  run_migrations_on_startup: false\n"
        "  setup_checkpointer_on_startup: false\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("FELOPS_CONFIG_PATH", str(custom_yaml))

    settings = Settings(_env_file=None)

    assert settings.database.checkpointer_backend == "memory"
    assert settings.database.min_size == 2
    assert settings.database.max_size == 20
    assert settings.database.connect_timeout == 5.5
    assert settings.database.pool_timeout == 7.5
    assert settings.database.statement_timeout_ms == 15_000
    assert settings.database.max_idle == 120.0
    assert settings.database.max_lifetime == 1800.0
    assert settings.database.run_migrations_on_startup is False
    assert settings.database.setup_checkpointer_on_startup is False


def test_ingestion_chunking_defaults_and_config_conversion() -> None:
    settings = Settings(_env_file=None)

    chunking = settings.ingestion.chunking
    assert chunking.strategy == "heading"
    assert chunking.chunk_size == 1000
    assert chunking.chunk_overlap == 100
    assert chunking.include_heading_context is True
    assert chunking.to_chunking_config() == ChunkingConfig(
        chunk_size=1000, chunk_overlap=100
    )


def test_ingestion_chunking_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INGESTION__CHUNKING__STRATEGY", "fixed")
    monkeypatch.setenv("INGESTION__CHUNKING__CHUNK_SIZE", "600")
    monkeypatch.setenv("INGESTION__CHUNKING__CHUNK_OVERLAP", "50")
    monkeypatch.setenv("INGESTION__CHUNKING__INCLUDE_HEADING_CONTEXT", "false")

    settings = Settings(_env_file=None)

    chunking = settings.ingestion.chunking
    assert chunking.strategy == "fixed"
    assert chunking.chunk_size == 600
    assert chunking.chunk_overlap == 50
    assert chunking.include_heading_context is False
    assert chunking.to_chunking_config() == ChunkingConfig(
        chunk_size=600, chunk_overlap=50
    )


@pytest.mark.parametrize("field", ["chunk_size", "chunk_overlap"])
def test_ingestion_chunking_rejects_bool_sizes(field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        Settings(_env_file=None, ingestion={"chunking": {field: True}})


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(100, 100), (100, 101), (1, 1)],
)
def test_ingestion_chunking_rejects_overlap_not_less_than_size(
    chunk_size: int, chunk_overlap: int
) -> None:
    with pytest.raises(
        ValidationError,
        match=(
            "ingestion.chunking.chunk_overlap must be less than "
            "ingestion.chunking.chunk_size"
        ),
    ):
        Settings(
            _env_file=None,
            ingestion={
                "chunking": {
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap,
                }
            },
        )


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_ingestion_chunking_rejects_non_positive_chunk_size(chunk_size: int) -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            ingestion={"chunking": {"chunk_size": chunk_size, "chunk_overlap": 0}},
        )


def test_ingestion_chunking_rejects_unknown_strategy() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ingestion={"chunking": {"strategy": "semantic"}})
