"""PolicyEvaluator protocol — §4 Policy, §5.1.

Boundary between orchestration (``policy_check``) and the Policy Engine
service.  Graph nodes import this Protocol rather than ``felops.services`` so
the ``orchestrator`` layer keeps its strict ``ports | domain`` import contract.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from felops.domain.agent import AgentConfig, AgentRef
from felops.domain.policy import Decision
from felops.domain.tools import ToolCall


@runtime_checkable
class PolicyEvaluator(Protocol):
    """Evaluate a proposed tool call against policy rules."""

    def evaluate(
        self,
        call: ToolCall,
        agent_ref: AgentRef,
        agent_config: AgentConfig | None,
    ) -> Decision:
        """Return the policy ``Decision`` for *call*."""
        ...


__all__ = ["PolicyEvaluator"]
