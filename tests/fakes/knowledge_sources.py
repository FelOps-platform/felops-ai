"""Fakes for knowledge-source lifecycle tests (Task 3.11)."""

from __future__ import annotations

from felops.domain.events import EventEnvelope


class FakeImageStore:
    """Records per-source image cleanup and can simulate failure."""

    def __init__(self, *, raises: Exception | None = None) -> None:
        self.raises = raises
        self.deleted: list[tuple[str, str]] = []

    async def save(
        self,
        *,
        workspace_id: str,
        source_id: str,
        image_id: str,
        data: bytes,
        mime_type: str = "image/png",
    ) -> str:
        return f"{workspace_id}/{source_id}/{image_id}"

    async def delete_source(self, *, workspace_id: str, source_id: str) -> int:
        self.deleted.append((workspace_id, source_id))
        if self.raises is not None:
            raise self.raises
        return 1


class RecordingSender:
    """Task 3.10 sender boundary fake."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0
        self.events: list[EventEnvelope] = []

    async def send(self, event: EventEnvelope) -> None:
        self.calls += 1
        if self.fail:
            raise RuntimeError("webhook sender unavailable")
        self.events.append(event)
