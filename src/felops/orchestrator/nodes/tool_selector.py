"""tool_selector node — bind a proposed call to the catalog (§6.2, §6.3, §4.1 inv. 6).

The reasoner only *proposes* a call.  This node is the first gate: it accepts a
proposal only when the tool is in the sub-agent's effective set ``E_s``, still
exists in the catalog and is not deprecated, and its arguments satisfy the
tool's JSON Schema.  It then builds the ``ToolCall`` that carries the
connector id, ``params_hash`` and the per-attempt ``idem_key``.

Every failure is fail-closed: ``selected_tool_call`` stays ``None`` and
``tool_selection_error`` carries a stable reason that ``policy_check`` turns
into a ``DENY``.  Raw arguments are never logged.

Import rule: only felops.domain and felops.ports are imported here.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from collections.abc import Callable, Mapping
from typing import Any

from felops.domain.agent import AgentRef
from felops.domain.state import AgentState
from felops.domain.tools import ToolCall
from felops.ports.tools import ToolRegistryPort

logger = logging.getLogger(__name__)


def compute_params_hash(arguments: Mapping[str, Any]) -> str:
    """Return ``sha256:<hex>`` over the canonical JSON form of *arguments* (§6.5)."""
    canonical = json.dumps(
        dict(arguments),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    )
    return f"sha256:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"


def compute_idem_key(
    *,
    workspace_id: str,
    conversation_id: str,
    call_id: str,
    tool_id: str,
    params_hash: str,
) -> str:
    """Return a per-invocation-attempt idempotency key (contract §4.3).

    A fresh nonce makes every invocation attempt unique, so a later turn that
    repeats the same lookup is not answered from a stale Backend replay.  The
    executor reuses this exact key on its own retries, which is what makes
    those retries safe.
    """
    material = "|".join(
        (workspace_id, conversation_id, call_id, tool_id, params_hash, uuid.uuid4().hex)
    )
    return f"sha256:{hashlib.sha256(material.encode('utf-8')).hexdigest()}"


def _rejection(reason: str) -> dict[str, Any]:
    return {
        "proposed_tool_call": None,
        "selected_tool_call": None,
        "tool_selection_error": reason,
    }


def make_tool_selector_node(
    tool_registry: ToolRegistryPort | None = None,
) -> Callable[[AgentState], dict[str, Any]]:
    """Build the tool_selector node around an optional ``ToolRegistryPort``."""

    def tool_selector_node(state: AgentState) -> dict[str, Any]:
        proposed = state.proposed_tool_call
        if proposed is None:
            return _rejection("missing_tool_call")
        if tool_registry is None:
            return _rejection("tool_registry_unconfigured")
        if state.agent_config is None:
            return _rejection("missing_agent_config")

        if state.plan is not None:
            active_step = state.plan.current_step()
            if (
                active_step is not None
                and active_step.status == "running"
                and active_step.tool_id is not None
                and proposed.tool_id != active_step.tool_id
            ):
                logger.info(
                    "tool selection rejected: tool_id=%s reason=out_of_effective_set",
                    proposed.tool_id,
                )
                return _rejection("out_of_effective_set")

        agent_ref = AgentRef(
            agent_id=state.agent_id,
            sub_agent_id=state.sub_agent_id,
            audience=state.audience,
        )
        effective = tool_registry.effective_for(agent_ref, state.agent_config)
        spec = tool_registry.get(proposed.tool_id)
        if proposed.tool_id not in effective or spec is None or spec.deprecated:
            logger.info(
                "tool selection rejected: tool_id=%s reason=out_of_effective_set",
                proposed.tool_id,
            )
            return _rejection("out_of_effective_set")

        arguments = dict(proposed.arguments)
        try:
            params_hash = compute_params_hash(arguments)
        except ValueError:
            # Never log raw arguments: reject non-finite numbers fail-closed.
            logger.info(
                "tool selection rejected: tool_id=%s reason=invalid_arguments",
                spec.tool_id,
            )
            return _rejection("invalid_arguments")
        candidate = ToolCall(
            call_id=proposed.call_id,
            tool_id=spec.tool_id,
            connector_id=spec.connector_id,
            tool_name=spec.tool_id,
            arguments=arguments,
            params_hash=params_hash,
            idem_key=compute_idem_key(
                workspace_id=state.workspace_id,
                conversation_id=state.conversation_id,
                call_id=proposed.call_id,
                tool_id=spec.tool_id,
                params_hash=params_hash,
            ),
        )
        violations = tool_registry.validate_args(candidate)
        if violations:
            # Never log the arguments themselves: they are customer-supplied.
            logger.info(
                "tool selection rejected: tool_id=%s reason=invalid_arguments violations=%d",
                spec.tool_id,
                len(violations),
            )
            return _rejection("invalid_arguments")

        if any(
            prior.tool_id == spec.tool_id
            and prior.params_hash == params_hash
            and (prior.outcome or {}).get("status") == "succeeded"
            for prior in state.turn_tool_calls
        ):
            logger.info(
                "tool selection rejected: tool_id=%s reason=duplicate_tool_call",
                spec.tool_id,
            )
            return _rejection("duplicate_tool_call")

        return {
            "proposed_tool_call": None,
            "selected_tool_call": candidate,
            "tool_selection_error": None,
        }

    return tool_selector_node


tool_selector = make_tool_selector_node()
