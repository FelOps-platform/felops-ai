"""Unit tests for ConversationManager container wiring."""

from langgraph.checkpoint.memory import InMemorySaver

from felops.adapters.postgres.conversations import PostgresConversationRepository
from felops.app.container import init_container
from felops.app.settings import Settings
from felops.services.conversation_manager import ConversationManager, InMemoryConversationRepository


def _settings() -> Settings:
    return Settings(_env_file=None, database={"checkpointer_backend": "memory"})


def test_init_container_conversation_manager_wiring() -> None:
    c_default = init_container(_settings())
    assert isinstance(c_default.conversation_repository, InMemoryConversationRepository)
    assert isinstance(c_default.conversation_manager, ConversationManager)
    assert c_default.conversation_manager.repository is c_default.conversation_repository
    assert c_default.message_service._conversation_manager is c_default.conversation_manager

    repo = InMemoryConversationRepository()
    c_repo = init_container(_settings(), conversation_repository=repo)
    assert c_repo.conversation_repository is repo and c_repo.conversation_manager.repository is repo
    assert c_repo.message_service._conversation_manager is c_repo.conversation_manager

    mgr = ConversationManager(InMemoryConversationRepository())
    c_mgr = init_container(_settings(), conversation_manager=mgr)
    assert c_mgr.conversation_manager is mgr and c_mgr.message_service._conversation_manager is mgr

    class _FakePool:
        pass

    c_pg = init_container(_settings(), checkpointer=InMemorySaver(), postgres=_FakePool())  # type: ignore[arg-type]
    assert isinstance(c_pg.conversation_repository, PostgresConversationRepository)
    assert c_pg.conversation_manager.repository is c_pg.conversation_repository
