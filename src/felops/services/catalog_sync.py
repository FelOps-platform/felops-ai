"""Catalog synchronization and manifest drift checks (task 2.10, §4.3, §7).

Pure service layer for applying full catalog updates, checking sub-agent
manifest ``P_s`` drift against the active catalog, and performing fail-soft
startup catalog sync from a ``CatalogSource``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping

from pydantic import ValidationError

from felops.domain.tools import CatalogSnapshot
from felops.ports.tools import CatalogFetchError, CatalogSource, ToolRegistryPort

logger = logging.getLogger(__name__)

_AUTH_ERROR_STATUS_CODES = frozenset({401, 403})


def find_missing_predefined_tools(registry: ToolRegistryPort) -> dict[str, tuple[str, ...]]:
    """Return ``{sub_agent_id: (missing_tool_ids...)}`` for sub-agents missing ``P`` tools."""
    missing_by_subagent: dict[str, tuple[str, ...]] = {}
    for sub_agent_id in sorted(registry.subagent_ids):
        predefined = registry.predefined_tool_ids(sub_agent_id)
        if predefined is None:
            continue
        missing = tuple(tool_id for tool_id in sorted(predefined) if registry.get(tool_id) is None)
        if missing:
            missing_by_subagent[sub_agent_id] = missing
    return missing_by_subagent


def warn_missing_predefined_tools(registry: ToolRegistryPort) -> dict[str, tuple[str, ...]]:
    """Log warnings for missing or deprecated predefined tools without rejecting the catalog."""
    missing_by_subagent = find_missing_predefined_tools(registry)
    for sub_agent_id, missing_ids in missing_by_subagent.items():
        logger.warning(
            "Sub-agent %s has predefined tools missing from catalog: %s",
            sub_agent_id,
            ", ".join(missing_ids),
        )

    for sub_agent_id in sorted(registry.subagent_ids):
        predefined = registry.predefined_tool_ids(sub_agent_id)
        if predefined is None:
            continue
        deprecated_ids = tuple(
            tool_id
            for tool_id in sorted(predefined)
            if (spec := registry.get(tool_id)) is not None and spec.deprecated
        )
        if deprecated_ids:
            logger.warning(
                "Sub-agent %s has deprecated predefined tools in catalog: %s",
                sub_agent_id,
                ", ".join(deprecated_ids),
            )

    return missing_by_subagent


def apply_catalog_update(
    registry: ToolRegistryPort,
    payload: Mapping[str, object] | CatalogSnapshot,
) -> int:
    """Atomically apply a catalog snapshot, warn on ``P`` drift, and return applied tool count."""
    registry.apply_catalog(payload)
    tool_count = len(registry.catalog.tools)
    logger.info("Applied catalog update with %d tools.", tool_count)
    try:
        warn_missing_predefined_tools(registry)
    except Exception as exc:
        logger.warning(
            "Catalog update applied, but manifest drift check failed (%s).",
            type(exc).__name__,
        )
    return tool_count


async def sync_catalog_on_startup(
    source: CatalogSource | None,
    registry: ToolRegistryPort | None,
    *,
    timeout_seconds: float = 10.0,
) -> bool:
    """Pull the full catalog on startup, failing soft and keeping the seed catalog on error."""
    if source is None or registry is None:
        logger.debug("Skipping startup catalog sync because source or registry is not configured.")
        return False

    try:
        snapshot = await asyncio.wait_for(source.fetch_catalog(), timeout=timeout_seconds)
        apply_catalog_update(registry, snapshot)
    except CatalogFetchError as exc:
        if exc.status_code in _AUTH_ERROR_STATUS_CODES:
            logger.error(
                "Startup catalog sync failed with auth error (status=%s, retryable=%s); "
                "keeping seed catalog.",
                exc.status_code,
                exc.retryable,
            )
        else:
            logger.warning(
                "Startup catalog sync failed (status=%s, retryable=%s); keeping seed catalog.",
                exc.status_code,
                exc.retryable,
            )
        return False
    except TimeoutError:
        logger.warning(
            "Startup catalog sync timed out after %.1fs; keeping seed catalog.",
            timeout_seconds,
        )
        return False
    except (ValidationError, ValueError) as exc:
        logger.warning(
            "Startup catalog sync received invalid catalog (%s); keeping seed catalog.",
            type(exc).__name__,
        )
        return False
    except Exception as exc:
        logger.warning(
            "Startup catalog sync failed unexpectedly (%s); keeping seed catalog.",
            type(exc).__name__,
        )
        return False

    return True


__all__ = [
    "apply_catalog_update",
    "find_missing_predefined_tools",
    "sync_catalog_on_startup",
    "warn_missing_predefined_tools",
]
