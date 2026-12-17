"""Tool Registry v0 (task 2.1, §4.1).

The registry is the single owner of the system catalog and of each sub-agent's
manifest ``P_s``.  Every consumer (planner, ``tool_selector``, policy, executor)
obtains tools only through ``effective_for(agent_ref, agent_config)``; the
effective set is derived as ``E_s = P_s ∩ S`` (via the pure ``effective_tools``
function) and then narrowed to tools that still exist in the catalog and are
not deprecated (§4.1 invariants 1, 4 and 6).

Warnings such as ``unknown_tool`` and ``tool_removed`` are a
``config:validate`` concern (4.10) and are not emitted here yet; the registry
simply keeps those ids out of ``E``.  Argument validation uses the tool's
``parameters`` JSON Schema (Draft 2020-12).
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, NoReturn

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from referencing import Registry
from referencing._core import Resolver
from referencing.exceptions import NoSuchResource, Unresolvable
from referencing.jsonschema import DRAFT202012

from felops.domain.agent import (
    DEFAULT_AUDIENCE,
    DEFAULT_SUB_AGENT_ID,
    AgentRef,
    SubAgentSpec,
)
from felops.domain.state import AgentConfig, ToolCall
from felops.domain.tools import CatalogSnapshot, ToolSpec, effective_tools


def load_subagent_specs(manifest_dir: Path) -> dict[str, SubAgentSpec]:
    """Load every ``*.json`` sub-agent manifest in *manifest_dir*.

    Manifests are versioned with the code and never come from the backend
    (§4.1 inv. 3).  A missing or empty directory is a deployment error: booting
    with zero sub-agents would silently deny every tool call.  A duplicate
    ``sub_agent_id`` is a deployment error too.
    """
    _check_manifest_dir(manifest_dir)

    specs: dict[str, SubAgentSpec] = {}
    for path in sorted(manifest_dir.glob("*.json")):
        if path.is_file():
            _add_subagent_spec(specs, _load_subagent_spec(path))
    if not specs:
        raise ValueError(f"no sub-agent manifests found in {manifest_dir}")
    return specs


def _check_manifest_dir(manifest_dir: Path) -> None:
    if not manifest_dir.exists():
        raise FileNotFoundError(f"sub-agent manifest directory not found: {manifest_dir}")
    if not manifest_dir.is_dir():
        raise NotADirectoryError(f"sub-agent manifest path is not a directory: {manifest_dir}")


def _load_subagent_spec(path: Path) -> SubAgentSpec:
    return SubAgentSpec.model_validate(json.loads(path.read_text(encoding="utf-8")))


def _add_subagent_spec(specs: dict[str, SubAgentSpec], spec: SubAgentSpec) -> None:
    if spec.sub_agent_id in specs:
        raise ValueError(f"duplicate sub_agent_id in manifests: {spec.sub_agent_id}")
    specs[spec.sub_agent_id] = spec


def _validate_schemas(catalog: CatalogSnapshot) -> None:
    """Fail fast when a catalog entry is not a valid, self-contained JSON Schema."""
    for tool in catalog.tools:
        try:
            Draft202012Validator.check_schema(tool.parameters)
        except SchemaError as exc:
            raise ValueError(f"invalid JSON Schema for tool {tool.tool_id}: {exc.message}") from exc
        _check_refs(tool.tool_id, tool.parameters)


# Keywords whose values are instance data, not subschemas.
_DATA_KEYWORDS = frozenset({"const", "default", "enum", "examples"})
# Keywords whose values are dict maps of name -> subschema (keys are not schema keywords).
_SCHEMA_MAP_KEYWORDS = frozenset(
    {"$defs", "definitions", "properties", "patternProperties", "dependentSchemas"}
)
_REF_KEYWORDS = frozenset({"$ref", "$dynamicRef"})


def _deny_remote_retrieval(uri: str) -> NoReturn:
    """Offline referencing retrieve hook that blocks all outbound schema fetches."""
    raise NoSuchResource(ref=uri)


def _walk_schema_refs(
    tool_id: str,
    node: Any,
    resolver: Resolver[Any],
    *,
    is_root: bool = False,
) -> None:
    if isinstance(node, dict):
        if not is_root and isinstance(node.get("$id"), str):
            resolver = resolver.in_subresource(DRAFT202012.create_resource(node))
        for key, value in node.items():
            if key in _REF_KEYWORDS and isinstance(value, str):
                if not value.startswith("#"):
                    raise ValueError(
                        f"invalid JSON Schema for tool {tool_id}: non-local $ref {value!r}"
                    )
                try:
                    resolver.lookup(value)
                except (Unresolvable, NoSuchResource) as exc:
                    raise ValueError(
                        f"invalid JSON Schema for tool {tool_id}: unresolvable $ref {value!r}"
                    ) from exc
            elif key in _SCHEMA_MAP_KEYWORDS and isinstance(value, dict):
                for subschema in value.values():
                    _walk_schema_refs(tool_id, subschema, resolver)
            elif key not in _DATA_KEYWORDS:
                _walk_schema_refs(tool_id, value, resolver)
    elif isinstance(node, list):
        for item in node:
            _walk_schema_refs(tool_id, item, resolver)


def _check_refs(tool_id: str, schema: Mapping[str, Any]) -> None:
    """Reject ``$ref`` and ``$dynamicRef`` targets that are non-local or unresolvable.

    The catalog is self-contained and the registry never fetches remote
    schemas, so a ref that cannot be resolved here would only fail later, in
    ``validate_args``.
    """
    resolver = (
        Registry(retrieve=_deny_remote_retrieval)
        .with_resource("", DRAFT202012.create_resource(schema))
        .resolver()
    )
    _walk_schema_refs(tool_id, schema, resolver, is_root=True)


def _error_sort_key(error: ValidationError) -> tuple[tuple[str, ...], str]:
    return tuple(str(part) for part in error.absolute_path), error.message


def _format_error(error: ValidationError) -> str:
    path = ".".join(str(part) for part in error.absolute_path)
    return f"{path}: {error.message}" if path else error.message


class ToolRegistry:
    """Read-only catalog copy plus per-sub-agent effective tool sets (§4.1)."""

    def __init__(
        self,
        catalog: CatalogSnapshot,
        subagents: Mapping[str, SubAgentSpec] | None = None,
    ) -> None:
        _validate_schemas(catalog)
        self._catalog = catalog
        self._subagents = dict(subagents or {})

    @classmethod
    def from_files(cls, catalog_path: Path, manifest_dir: Path) -> ToolRegistry:
        """Build a registry from the catalog snapshot and manifest files."""
        catalog = CatalogSnapshot.model_validate(
            json.loads(catalog_path.read_text(encoding="utf-8"))
        )
        return cls(catalog, load_subagent_specs(manifest_dir))

    @property
    def catalog(self) -> CatalogSnapshot:
        return self._catalog

    @property
    def subagent_ids(self) -> frozenset[str]:
        """Return the set of registered sub-agent identifiers."""
        return frozenset(self._subagents)

    def predefined_tool_ids(self, sub_agent_id: str) -> frozenset[str] | None:
        """Return ``P_s`` for *sub_agent_id*, or ``None`` if unknown (immutable copy)."""
        spec = self._subagents.get(sub_agent_id)
        if spec is None:
            return None
        return frozenset(spec.predefined_tool_ids)

    def apply_catalog(self, payload: Mapping[str, object] | CatalogSnapshot) -> None:
        """Replace the local catalog copy with a full backend snapshot (§4.3).

        An invalid snapshot raises and leaves the current copy untouched, so a
        bad push cannot corrupt the catalog.
        """
        raw: Any = (
            copy.deepcopy(payload.model_dump())
            if isinstance(payload, CatalogSnapshot)
            else copy.deepcopy(dict(payload))
        )
        catalog = CatalogSnapshot.model_validate(raw)
        _validate_schemas(catalog)
        self._catalog = catalog

    def get(self, tool_id: str) -> ToolSpec | None:
        """Return the catalog entry for *tool_id*, or ``None`` when absent."""
        return self._catalog.get(tool_id)

    def effective_for(self, agent_ref: AgentRef, agent_config: AgentConfig) -> frozenset[str]:
        """Return ``E_s = P_s ∩ S`` for the sub-agent, minus unusable tools.

        Tools that are missing from the catalog or deprecated are dropped
        (§4.1 inv. 4); the caller may report them as config warnings.
        """
        catalog = self._catalog
        return self._effective_for_catalog(catalog, agent_ref, agent_config)

    def recompute(
        self,
        agent_config: AgentConfig,
        *,
        agent_id: str = "config",
        audience: Literal["external", "internal"] = DEFAULT_AUDIENCE,
    ) -> dict[str, frozenset[str]]:
        """Derive ``E_s = P_s ∩ S`` for each sub-agent in *agent_config* (§4.1)."""
        catalog = self._catalog
        sub_agents = agent_config.sub_agents or [DEFAULT_SUB_AGENT_ID]
        result: dict[str, frozenset[str]] = {}
        for sub_agent_id in sub_agents:
            normalized = sub_agent_id.strip()
            if not normalized:
                result[sub_agent_id] = frozenset()
                continue
            ref = AgentRef(
                agent_id=agent_id,
                sub_agent_id=normalized,
                audience=audience,
            )
            result[ref.sub_agent_id] = self._effective_for_catalog(catalog, ref, agent_config)
        return result

    def _effective_for_catalog(
        self,
        catalog: CatalogSnapshot,
        agent_ref: AgentRef,
        agent_config: AgentConfig,
    ) -> frozenset[str]:
        subagent = self._subagents.get(agent_ref.sub_agent_id)
        if subagent is None or subagent.audience != agent_ref.audience:
            return frozenset()
        selected = {tool.tool_id for tool in agent_config.tools}
        candidates = effective_tools(subagent.predefined_tool_ids, selected)
        return frozenset(tool_id for tool_id in candidates if self._is_usable(catalog, tool_id))

    @staticmethod
    def _is_usable(catalog: CatalogSnapshot, tool_id: str) -> bool:
        spec = catalog.get(tool_id)
        return spec is not None and not spec.deprecated

    def validate_args(self, call: ToolCall) -> list[str]:
        """Validate *call* arguments against the tool's ``parameters`` schema.

        Returns a deterministic list of human-readable violations; an empty
        list means the call is valid.  An unknown tool id or a schema whose
        ``$ref`` cannot be resolved is itself a violation.
        """
        catalog = self._catalog
        spec = catalog.get(call.tool_id)
        if spec is None:
            return [f"unknown tool: {call.tool_id}"]
        if spec.deprecated:
            return [f"deprecated tool: {call.tool_id}"]
        offline_registry = Registry(retrieve=_deny_remote_retrieval).with_resource(
            "", DRAFT202012.create_resource(spec.parameters)
        )
        validator = Draft202012Validator(
            spec.parameters,
            registry=offline_registry,
            format_checker=Draft202012Validator.FORMAT_CHECKER,
        )
        try:
            errors = sorted(validator.iter_errors(call.arguments), key=_error_sort_key)
        except (Unresolvable, NoSuchResource):
            # Load-time checks reject bad refs; fail closed if one slips through.
            return [f"schema error for {call.tool_id}: unresolvable $ref"]
        return [_format_error(error) for error in errors]


__all__ = ["ToolRegistry", "load_subagent_specs"]
