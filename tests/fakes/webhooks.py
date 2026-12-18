from __future__ import annotations

from collections.abc import Callable

from felops.domain.events import EventEnvelope


class FakeWebhookSender:
    """Records envelopes, optionally calling a hook or failing before returning."""

    def __init__(
        self,
        *,
        result: bool = True,
        raises: Exception | None = None,
        on_send: Callable[[EventEnvelope], None] | None = None,
    ) -> None:
        self.envelopes: list[EventEnvelope] = []
        self.result = result
        self.raises = raises
        self.on_send = on_send

    async def send(self, envelope: EventEnvelope) -> bool:
        self.envelopes.append(envelope)
        if self.on_send is not None:
            self.on_send(envelope)
        if self.raises is not None:
            raise self.raises
        return self.result
