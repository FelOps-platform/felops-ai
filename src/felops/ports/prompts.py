from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Protocol, runtime_checkable


class PromptNotFound(LookupError):
    """No template named `name` exists at any level of the resolution order."""


class PromptScope(IntEnum):
    """Level a resolved prompt came from. Lower value = more specific."""

    SUB_AGENT = 1
    PLATFORM = 2


@dataclass(frozen=True, slots=True)
class PromptVersion:
    name: str
    version: str
    template: str
    scope: PromptScope


@runtime_checkable
class PromptStore(Protocol):  # file-backed, keyed by sub_agent_id (fallback: platform)
    def resolve(self, name: str, sub_agent_id: str | None = None) -> PromptVersion:
        """Return the template for `name`, checking `sub_agent_id` then platform default.

        Raises `PromptNotFound` if neither level has it.
        """
        ...
