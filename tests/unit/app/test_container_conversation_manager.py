"""Unit tests for ConversationManager container wiring."""

from langgraph.checkpoint.memory import InMemorySaver

from felops.adapters.postgres.conversations import PostgresConversationRepository
from felops.app.container import init_container
from felops.app.settings import Settings
from felops.services.conversation_manager import (
    ConversationManager,
    InMemoryConversationRepository,
)


def _settings() -> Settings:
    return Settings(_env_file=None, database={"checkpointer_backend": "memory"})


def test_init_container_defaults_to_in_memory_conversation_manager() -> None:
    container = init_container(_settings())

    assert isinstance(container.conversation_repository, InMemoryConversationRepository)
    assert isinstance(container.conversation_manager, ConversationManager)
    assert container.conversation_manager.repository is container.conversation_repository
    assert container.message_service._conversation_manager is container.conversation_manager


def test_init_container_wraps_injected_conversation_repository() -> None:
    repository = InMemoryConversationRepository()

    container = init_container(_settings(), conversation_repository=repository)

    assert container.conversation_repository is repository
    assert isinstance(container.conversation_manager, ConversationManager)
    assert container.conversation_manager.repository is repository
    assert container.message_service._conversation_manager is container.conversation_manager


def test_init_container_preserves_injected_conversation_manager() -> None:
    manager = ConversationManager(InMemoryConversationRepository())

    container = init_container(_settings(), conversation_manager=manager)

    assert container.conversation_manager is manager
    assert container.message_service._conversation_manager is manager


def test_init_container_uses_postgres_conversation_repository_when_pool_injected() -> None:
    class FakePostgresPool:
        pass

    container = init_container(
        _settings(),
        checkpointer=InMemorySaver(),
        postgres=FakePostgresPool(),  # type: ignore[arg-type]
    )

    assert isinstance(container.conversation_repository, PostgresConversationRepository)
    assert container.conversation_manager.repository is container.conversation_repository
