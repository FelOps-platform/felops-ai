"""Live Qdrant contract test (task 1.1).

Run with a Qdrant instance from `make up`:

    VECTOR__URL=http://localhost:6333 .venv/bin/pytest tests/integration -q

Skipped when `VECTOR__URL` is unset, so the default offline suite stays green.
The fixture uses a throw-away collection and removes it afterwards.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from qdrant_client import AsyncQdrantClient

from felops.adapters.vector import QdrantConfig, QdrantVectorStore
from felops.app.settings import Settings
from tests.unit.ports.test_vector_contract import (
    TestVectorStoreContract as _VectorStoreContract,
)

pytestmark = pytest.mark.skipif(
    not os.getenv("VECTOR__URL"),
    reason="VECTOR__URL is not set; start Qdrant with `make up`",
)


class TestQdrantVectorStoreLive(_VectorStoreContract):
    """The shared contract, against a real Qdrant server."""

    @pytest_asyncio.fixture
    async def store(self) -> AsyncIterator[QdrantVectorStore]:
        qdrant_cfg = Settings().vector.to_qdrant_config()
        client = AsyncQdrantClient(
            url=qdrant_cfg.url,
            api_key=qdrant_cfg.api_key,
            timeout=qdrant_cfg.timeout,
        )
        try:
            await client.collection_exists("__felops_health__")
        except Exception as exc:  # pragma: no cover - depends on the environment
            await client.close()
            pytest.skip(f"Qdrant is not reachable at {qdrant_cfg.url}: {exc}")

        collection = f"felops_test_{uuid.uuid4().hex}"
        adapter = QdrantVectorStore(
            QdrantConfig(
                collection_name=collection,
                url=qdrant_cfg.url,
                api_key=qdrant_cfg.api_key,
                timeout=qdrant_cfg.timeout,
                distance=qdrant_cfg.distance,
            ),
            client=client,
        )
        try:
            yield adapter
        finally:
            try:
                if await client.collection_exists(collection):
                    await client.delete_collection(collection)
            finally:
                await adapter.close()
