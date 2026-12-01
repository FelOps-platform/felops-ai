"""Unit tests for centralized `Settings` (YAML defaults + .env/env overrides)."""

from __future__ import annotations

from pathlib import Path

import pytest

from felops.app.settings import Settings
from felops.ports.llm import ProviderCaps


@pytest.fixture(autouse=True)
def _clear_external_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "FELOPS_CONFIG_PATH",
        "API_KEY",
        "LLM_PROVIDER",
        "LLM_MODEL",
        "LLM__PROVIDER",
        "LLM__MODEL",
        "PROMPTS__SOURCE",
        "PROMPTS__ROOT",
    ):
        monkeypatch.delenv(key, raising=False)


def test_loads_defaults_from_default_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "EMBEDDING_URL",
        "EMBEDDING_MODEL_ID",
        "EMBEDDING_DIM",
        "QDRANT_URL",
        "QDRANT_API_KEY",
        "API_KEY",
        "LLM_PROVIDER",
        "LLM_MODEL",
        "LLM__PROVIDER",
        "LLM__MODEL",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = Settings(_env_file=None)

    assert settings.embedding.model_id == "BAAI/bge-m3"
    assert settings.embedding.dim == 1024
    assert settings.embedding.batch_size == 32
    assert settings.embedding.timeout == 30.0
    assert settings.embedding.truncate is True
    assert settings.vector.collection_name == "felops_knowledge"
    assert settings.vector.timeout == 60
    assert settings.embedding_url is None
    assert settings.qdrant_url is None
    assert settings.llm.provider == "groq"
    assert settings.llm.model is None
    assert settings.llm.timeout == 30.0
    assert settings.llm.tools is True
    assert settings.llm.json_mode is True
    assert settings.llm.max_ctx == 131_072
    assert settings.prompts.source == "file"
    assert settings.prompts.root == "prompts"
    assert settings.resolve_prompts_root() == Path(__file__).resolve().parents[3] / "prompts"


def test_dotenv_and_env_override_yaml_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "EMBEDDING_URL=http://localhost:8081\n"
        "EMBEDDING_MODEL_ID=from-dotenv\n"
        "QDRANT_URL=http://localhost:6333\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("EMBEDDING_MODEL_ID", "from-os-env")
    monkeypatch.setenv("EMBEDDING__BATCH_SIZE", "16")
    monkeypatch.setenv("VECTOR__COLLECTION_NAME", "custom_collection")
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")

    settings = Settings(_env_file=env_file)

    assert settings.embedding_url == "http://localhost:8081"
    assert settings.embedding.model_id == "from-os-env"
    assert settings.embedding.batch_size == 16
    assert settings.vector.collection_name == "custom_collection"
    assert settings.api_key == "test-key"
    assert settings.llm_provider == "openai"
    assert settings.llm_model == "gpt-4o-mini"
    assert settings.llm.provider == "openai"
    assert settings.llm.model == "gpt-4o-mini"

    llm_cfg = settings.to_litellm_config()
    assert llm_cfg["provider"] == "openai"
    assert llm_cfg["default_model"] == "gpt-4o-mini"
    assert llm_cfg["api_key"] == "test-key"
    assert llm_cfg["timeout"] == 30.0
    assert llm_cfg["capabilities"] == ProviderCaps(
        tools=True, json_mode=True, max_ctx=131_072
    )

    tei_cfg = settings.to_tei_config()
    assert tei_cfg.url == "http://localhost:8081"
    assert tei_cfg.model_id == "from-os-env"
    assert tei_cfg.dim == 1024
    assert tei_cfg.batch_size == 16

    qdrant_cfg = settings.to_qdrant_config()
    assert qdrant_cfg.url == "http://localhost:6333"
    assert qdrant_cfg.collection_name == "custom_collection"
    assert qdrant_cfg.timeout == 60


def test_blank_urls_require_explicit_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_URL", "   ")
    monkeypatch.setenv("QDRANT_URL", "")

    settings = Settings(_env_file=None)

    with pytest.raises(ValueError, match="EMBEDDING_URL"):
        settings.to_tei_config()
    with pytest.raises(ValueError, match="QDRANT_URL"):
        settings.to_qdrant_config()


@pytest.mark.parametrize("api_key", [None, "", "   ", "your_api_key_here", "changeme"])
def test_litellm_config_rejects_missing_or_placeholder_api_keys(
    api_key: str | None,
) -> None:
    settings = Settings(_env_file=None, api_key=api_key)

    with pytest.raises(ValueError, match="API_KEY"):
        settings.to_litellm_config()


@pytest.mark.parametrize("provider", [None, "", "your_provider_here", "placeholder-provider"])
def test_litellm_config_rejects_missing_or_placeholder_provider(
    provider: str | None,
) -> None:
    settings = Settings(
        _env_file=None,
        api_key="test-key",
        llm={"provider": provider},
    )

    with pytest.raises(ValueError, match="llm.provider"):
        settings.to_litellm_config()


def test_blank_llm_flat_overrides_are_normalized(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEY", "   ")
    monkeypatch.setenv("LLM_PROVIDER", "  ")
    monkeypatch.setenv("LLM_MODEL", "")

    settings = Settings(_env_file=None)

    assert settings.api_key is None
    assert settings.llm_provider is None
    assert settings.llm_model is None
    assert settings.llm.provider == "groq"
    assert settings.llm.model is None


def test_resolve_prompts_root_supports_absolute_and_repo_relative_paths(
    tmp_path: Path,
) -> None:
    relative = Settings(_env_file=None, prompts={"root": "custom-prompts"})
    absolute = Settings(_env_file=None, prompts={"root": str(tmp_path)})

    assert relative.resolve_prompts_root() == (
        Path(__file__).resolve().parents[3] / "custom-prompts"
    )
    assert absolute.resolve_prompts_root() == tmp_path.resolve()


def test_felops_config_path_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in (
        "EMBEDDING_URL",
        "EMBEDDING_MODEL_ID",
        "EMBEDDING_DIM",
        "EMBEDDING__BATCH_SIZE",
        "QDRANT_URL",
        "QDRANT_API_KEY",
        "VECTOR__COLLECTION_NAME",
    ):
        monkeypatch.delenv(var, raising=False)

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
