"""Retrieved knowledge chunk value object.

``Chunk`` lives in its own module because it is a pure domain value object
shared by retrieval ports, graph state, and adapters.  Keeping it out of
``felops.domain.state`` matters for the architecture contracts: ``state``
imports ``langchain_core``/``langgraph`` for messages, and ports must not
depend on those frameworks even indirectly.  ``felops.domain.state`` re-exports
``Chunk`` so existing ``from felops.domain.state import Chunk`` imports keep
working.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Chunk(BaseModel, frozen=True):
    """A retrieved knowledge chunk with citation"""

    chunk_id: str
    source_id: str
    content: str
    score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
