"""Unit tests for felops.domain.workspace  WorkspaceContext, NameSpace."""

import pytest
from pydantic import ValidationError

from felops.domain.workspace import NameSpace, WorkspaceContext, make_thread_id

# WorkspaceContext


class TestWorkspaceContext:
    def test_creation(self):
        ctx = WorkspaceContext(workspace_id="ws-1")
        assert ctx.workspace_id == "ws-1"

    def test_empty_workspace_id_rejected(self):
        with pytest.raises(ValidationError):
            WorkspaceContext(workspace_id="")

    def test_frozen_rejects_mutation(self):
        ctx = WorkspaceContext(workspace_id="ws-1")
        with pytest.raises(ValidationError):
            ctx.workspace_id = "ws-2"  # type: ignore[misc]

    def test_hashable(self):
        ctx = WorkspaceContext(workspace_id="ws-1")
        d = {ctx: "value"}
        assert d[ctx] == "value"

    def test_equality(self):
        a = WorkspaceContext(workspace_id="ws-1")
        b = WorkspaceContext(workspace_id="ws-1")
        assert a == b

    def test_inequality(self):
        a = WorkspaceContext(workspace_id="ws-1")
        b = WorkspaceContext(workspace_id="ws-2")
        assert a != b

    def test_usable_in_set(self):
        a = WorkspaceContext(workspace_id="ws-1")
        b = WorkspaceContext(workspace_id="ws-1")
        assert len({a, b}) == 1


# NameSpace


class TestNamespace:
    def test_creation(self):
        ns = NameSpace(workspace_id="ws-1", agent_id="ag-1", source_id="src-1")
        assert ns.workspace_id == "ws-1"
        assert ns.agent_id == "ag-1"
        assert ns.source_id == "src-1"

    def test_empty_workspace_id_rejected(self):
        with pytest.raises(ValidationError):
            NameSpace(workspace_id="", agent_id="ag-1", source_id="src-1")

    def test_empty_agent_id_rejected(self):
        with pytest.raises(ValidationError):
            NameSpace(workspace_id="ws-1", agent_id="", source_id="src-1")

    def test_empty_source_id_rejected(self):
        with pytest.raises(ValidationError):
            NameSpace(workspace_id="ws-1", agent_id="ag-1", source_id="")

    def test_blank_source_id_rejected(self):
        with pytest.raises(ValidationError):
            NameSpace(workspace_id="ws-1", agent_id="ag-1", source_id="   ")

    def test_source_id_defaults_to_none_for_agent_wide_reads(self):
        ns = NameSpace(workspace_id="ws-1", agent_id="ag-1")
        assert ns.source_id is None

    def test_source_id_none_is_hashable_and_distinct_from_a_source(self):
        agent_ns = NameSpace(workspace_id="ws-1", agent_id="ag-1")
        source_ns = NameSpace(workspace_id="ws-1", agent_id="ag-1", source_id="src-1")
        assert agent_ns != source_ns
        assert len({agent_ns, agent_ns}) == 1

    def test_frozen_rejects_mutation(self):
        ns = NameSpace(workspace_id="ws-1", agent_id="ag-1", source_id="src-1")
        with pytest.raises(ValidationError):
            ns.workspace_id = "ws-2"  # type: ignore[misc]

    def test_hashable(self):
        ns = NameSpace(workspace_id="ws-1", agent_id="ag-1", source_id="src-1")
        d = {ns: "ok"}
        assert d[ns] == "ok"

    def test_equality(self):
        a = NameSpace(workspace_id="ws-1", agent_id="ag-1", source_id="src-1")
        b = NameSpace(workspace_id="ws-1", agent_id="ag-1", source_id="src-1")
        assert a == b

    def test_inequality_on_source(self):
        a = NameSpace(workspace_id="ws-1", agent_id="ag-1", source_id="src-1")
        b = NameSpace(workspace_id="ws-1", agent_id="ag-1", source_id="src-2")
        assert a != b

    def test_usable_in_set(self):
        a = NameSpace(workspace_id="ws-1", agent_id="ag-1", source_id="src-1")
        b = NameSpace(workspace_id="ws-1", agent_id="ag-1", source_id="src-1")
        assert len({a, b}) == 1


class TestIngressId:
    def test_accepts_string_and_integer_ids(self):
        from pydantic import TypeAdapter

        from felops.domain.workspace import IngressId

        adapter = TypeAdapter(IngressId)
        assert adapter.validate_python("ws-1") == "ws-1"
        assert adapter.validate_python(12) == "12"

    @pytest.mark.parametrize("value", [True, False, None, "", "   "])
    def test_rejects_invalid_ids(self, value):
        from pydantic import TypeAdapter

        from felops.domain.workspace import IngressId

        with pytest.raises(ValidationError):
            TypeAdapter(IngressId).validate_python(value)


class TestWorkspaceIdRules:
    @pytest.mark.parametrize("value", ["a:b", ":", "  ", " : "])
    def test_rejects_blank_or_colon(self, value):
        with pytest.raises(ValidationError):
            WorkspaceContext(workspace_id=value)

    def test_strips_whitespace(self):
        assert WorkspaceContext(workspace_id=" ws-1 ").workspace_id == "ws-1"

    def test_thread_ids_cannot_collide(self):
        # ("ws", "1:conv") and ("ws:1", "conv") used to both give "ws:1:conv".
        with pytest.raises(ValidationError):
            WorkspaceContext(workspace_id="ws:1")
        assert make_thread_id("ws", "1:conv") == "ws:1:conv"

    def test_ingress_id_is_stripped(self):
        from pydantic import TypeAdapter

        from felops.domain.workspace import IngressId

        assert TypeAdapter(IngressId).validate_python("  12  ") == "12"
