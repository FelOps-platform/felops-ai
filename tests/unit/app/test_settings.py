"""Unit tests for centralized `Settings` (YAML defaults + .env/env `__` overrides)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from felops.app.settings import Settings
from felops.ports.llm import ProviderCaps

_EXTERNAL_ENV_KEYS = (
    "FELOPS_CONFIG_PATH",
    "EMBEDDING__URL",
    "EMBEDDING__MODEL_ID",
    "EMBEDDING__DIM",
    "EMBEDDING__BATCH_SIZE",
    "EMBEDDING__TIMEOUT",
    "EMBEDDING__TRUNCATE",
    "VECTOR__URL",
    "VECTOR__API_KEY",
    "VECTOR__COLLECTION_NAME",
    "VECTOR__TIMEOUT",
    "INGESTION__FETCH__TIMEOUT_SECONDS",
    "INGESTION__FETCH__MAX_BYTES",
    "INGESTION__FETCH__REQUIRE_HTTPS",
    "INGESTION__FETCH__ALLOWED_HOSTS",
    "INGESTION__FETCH__ALLOW_PRIVATE_HOSTS",
    "INGESTION__FETCH__ALLOWED_CONTENT_TYPES",
    "LLM__API_KEY",
    "LLM__PROVIDER",
    "LLM__MODEL",
    "LLM__TIMEOUT",
    "LLM__TOOLS",
    "LLM__JSON_MODE",
    "LLM__MAX_CTX",
    "PROMPTS__ROOT",
    "AUTH__BACKEND_IDENTITY_TOKEN",
    "AUTH__AI_IDENTITY_TOKEN",
    "BACKEND__URL",
    "BACKEND__TIMEOUT",
    "BACKEND__MAX_RUNNING_POLLS",
    "BACKEND__RUNNING_POLL_INTERVAL",
)


@pytest.fixture(autouse=True)
def _clear_external_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _EXTERNAL_ENV_KEYS:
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
