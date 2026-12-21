"""Unit tests for Task 4.1: file prompt templates v1, slot rendering, and version tracking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage

from felops.adapters.prompts.file_store import FilePromptStore
from felops.domain.agent import AgentConfig, AgentRef
from felops.domain.conversation import ConversationMode
from felops.domain.events import EventType
from felops.domain.plan import Plan, PlanRequest, PlanResult, PlanStep
from felops.domain.prompts import render_slots
from felops.domain.state import AgentState
from felops.domain.tools import ToolSpec
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.graph import build_graph, make_thread_config
from felops.orchestrator.nodes.guardrails import make_guardrails_in_node
from felops.orchestrator.nodes.planner import make_planner_node
from felops.orchestrator.nodes.reasoner import _format_tool_use_instruction, make_reasoner_node
from felops.orchestrator.nodes.responder import make_responder_node
from felops.orchestrator.nodes.router import make_router_node
from felops.ports.llm import LLMError, LLMRequest, LLMResponse, ProviderCaps
from felops.services.conversation_manager import (
    ConversationManager,
    InMemoryConversationRepository,
)
from felops.services.planner import Planner

_REPO_PROMPTS = Path(__file__).resolve().parents[3] / "prompts"


class _FakeLLM:
    def __init__(self, text: str = '{"steps": []}') -> None:
        self._text = text
        self.requests: list[LLMRequest] = []
        self.capabilities = ProviderCaps(json_mode=True, tools=True, max_ctx=8192)

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        return LLMResponse(text=self._text, finish_reason="stop")

    def stream(self, request: LLMRequest):
        self.requests.append(request)

        async def _gen():
            yield LLMResponse(text=self._text, finish_reason="stop")

        return _gen()


class _FakeCatalog:
    def __init__(self, specs: tuple[ToolSpec, ...]) -> None:
        self.tools = specs


class _FakeRegistry:
    def __init__(self, specs: tuple[ToolSpec, ...]) -> None:
        self._specs = specs
        self.catalog = _FakeCatalog(specs)

    def effective_for(self, agent_ref: AgentRef, config: AgentConfig | None) -> frozenset[str]:
        return frozenset(spec.tool_id for spec in self._specs)

    def get(self, tool_id: str) -> ToolSpec | None:
        for spec in self._specs:
            if spec.tool_id == tool_id:
                return spec
        return None


def _make_state(
    text: str = "What is your refund policy?",
    *,
    sub_agent_id: str = "customer_support",
    prompt_versions: dict[str, str] | None = None,
) -> AgentState:
    return AgentState(
        workspace_id="ws-1",
        agent_id="agent-1",
        sub_agent_id=sub_agent_id,
        messages=[HumanMessage(content=text)],
        agent_config=AgentConfig(name="Support Bot"),
        prompt_versions=prompt_versions or {},
    )


def _sample_tool() -> ToolSpec:
    return ToolSpec(
        tool_id="orders.get",
        connector_id="shopify",
        description="Look up an order by ID.",
        parameters={"type": "object", "properties": {"order_id": {"type": "string"}}},
        result_summary="Order {order_id}",
        effect_summary=None,
        version=1,
    )


def test_render_slots_single_pass_and_unknown_dropped(caplog: pytest.LogCaptureFixture) -> None:
    template = "Tools: [[tools_list]]\nIgnore: [[unknown_slot]]"
    # Inserted literal [[unknown_slot]] must NOT be re-scanned or stripped.
    rendered = render_slots(template, {"tools_list": "a, [[unknown_slot]]"}, label="test")
    assert rendered == "Tools: a, [[unknown_slot]]\nIgnore:"
    assert "unknown_slot" in caplog.text


def test_all_v1_platform_templates_resolve() -> None:
    store = FilePromptStore(_REPO_PROMPTS)
    for name in (
        "default",
        "wizard_block",
        "planner",
        "router",
        "responder",
        "tool_block",
        "planner_tool_block",
        "persona",
    ):
        resolved = store.resolve(name, "customer_support")
        assert resolved.version.startswith("sha256:")
        assert resolved.template.strip()


def test_guardrails_in_resets_prompt_versions() -> None:
    node = make_guardrails_in_node()
    state = _make_state(prompt_versions={"router": "sha256:stale", "responder": "sha256:stale2"})
    update = node(state)
    assert update["prompt_versions"] == {}


def test_router_resolves_version_without_trace_event(tmp_path: Path) -> None:
    platform_dir = tmp_path / "platform"
    sub_dir = tmp_path / "billing"
    platform_dir.mkdir(parents=True)
    sub_dir.mkdir(parents=True)
    (platform_dir / "router.md").write_text("platform router", encoding="utf-8")
    (sub_dir / "router.md").write_text("billing router override", encoding="utf-8")

    store = FilePromptStore(tmp_path)
    expected = store.resolve("router", "billing").version
    node = make_router_node(prompt_store=store)
    update = node(_make_state("Hi there", sub_agent_id="billing"))

    assert update["route"] == "greeting"
    assert update["prompt_versions"] == {"router": expected}
    assert "execution_trace" not in update


def test_responder_resolves_version_and_preserves_contract_payload(tmp_path: Path) -> None:
    platform_dir = tmp_path / "platform"
    platform_dir.mkdir(parents=True)
    (platform_dir / "responder.md").write_text("platform responder", encoding="utf-8")

    store = FilePromptStore(tmp_path)
    expected = store.resolve("responder", "customer_support").version
    node = make_responder_node(llm_configured=False, prompt_store=store)
    state = _make_state("Hi", prompt_versions={"router": "sha256:1111111111111111"})
    update = node(state)

    assert update["prompt_versions"] == {
        "router": "sha256:1111111111111111",
        "responder": expected,
    }
    final_events = [
        ev for ev in update["execution_trace"] if ev.event_type == EventType.MESSAGE_FINAL.value
    ]
    assert len(final_events) == 1
    assert set(final_events[0].data.keys()) == {"message_id", "text", "citations"}


@pytest.mark.asyncio
async def test_planner_renders_tool_block_and_records_all_versions(tmp_path: Path) -> None:
    platform_dir = tmp_path / "platform"
    platform_dir.mkdir(parents=True)
    (platform_dir / "planner.md").write_text("Plan concisely.", encoding="utf-8")
    (platform_dir / "persona.md").write_text("Support persona.", encoding="utf-8")
    (platform_dir / "wizard_block.md").write_text("Name: [[agent_name]]", encoding="utf-8")
    (platform_dir / "planner_tool_block.md").write_text(
        "CUSTOM TOOLS:\n[[tools_list]]", encoding="utf-8"
    )

    store = FilePromptStore(tmp_path)
    llm = _FakeLLM(
        '{"steps": [{"step_id": "step_1", "description": "Fetch order", '
        '"tool_id": "orders.get", "depends_on": [], "arguments": {"order_id": "123"}}]}'
    )
    registry = _FakeRegistry((_sample_tool(),))
    planner = Planner(llm=llm, tool_registry=registry, prompt_store=store)

    req = PlanRequest(
        workspace_id="ws-1",
        agent_id="agent-1",
        sub_agent_id="customer_support",
        user_message="Check order 123",
        agent_config=AgentConfig(name="Acme"),
        has_retriever=False,
    )
    result = await planner.plan(req)

    assert "CUSTOM TOOLS:\n- tool_id: orders.get" in llm.requests[0].messages[0].content
    assert result.prompt_version == store.resolve("planner", "customer_support").version
    assert result.prompt_versions == {
        "planner": store.resolve("planner", "customer_support").version,
        "persona": store.resolve("persona", "customer_support").version,
        "wizard_block": store.resolve("wizard_block", "customer_support").version,
        "planner_tool_block": store.resolve("planner_tool_block", "customer_support").version,
    }


@pytest.mark.asyncio
async def test_planner_node_merges_prompt_versions() -> None:
    class _StubPlanner:
        async def plan(self, request: PlanRequest) -> PlanResult:
            return PlanResult(
                plan=Plan(
                    steps=[
                        PlanStep(
                            step_id="step_1",
                            description="Lookup",
                            tool_id="orders.get",
                        )
                    ]
                ),
                prompt_version="sha256:aaaa",
                prompt_versions={"planner": "sha256:aaaa", "planner_tool_block": "sha256:bbbb"},
            )

    node = make_planner_node(
        planner=_StubPlanner(),
        tool_registry=_FakeRegistry((_sample_tool(),)),
        has_retriever=False,
    )
    state = _make_state("Check order 1", prompt_versions={"router": "sha256:0000"})
    update = await node(state)

    assert update["prompt_versions"] == {
        "router": "sha256:0000",
        "planner": "sha256:aaaa",
        "planner_tool_block": "sha256:bbbb",
    }


@pytest.mark.asyncio
async def test_graph_records_sub_agent_override_and_refreshes_on_edit(tmp_path: Path) -> None:
    platform_dir = tmp_path / "platform"
    sub_dir = tmp_path / "custom_sub"
    platform_dir.mkdir(parents=True)
    sub_dir.mkdir(parents=True)
    (platform_dir / "router.md").write_text("platform router", encoding="utf-8")
    (platform_dir / "responder.md").write_text("platform responder", encoding="utf-8")
    (sub_dir / "router.md").write_text("custom router v1", encoding="utf-8")

    store = FilePromptStore(tmp_path)
    graph = build_graph(prompt_store=store)
    cfg = make_thread_config("ws-1", "conv-1")

    out1: dict[str, Any] = await graph.ainvoke(
        _make_state("hello", sub_agent_id="custom_sub"), config=cfg
    )
    v1_router = store.resolve("router", "custom_sub").version
    v_responder = store.resolve("responder", "custom_sub").version
    assert out1["prompt_versions"] == {"router": v1_router, "responder": v_responder}

    # Edit override without rebuilding graph or store -> hash updates next turn.
    (sub_dir / "router.md").write_text("custom router v2", encoding="utf-8")
    out2: dict[str, Any] = await graph.ainvoke(
        _make_state("hello again", sub_agent_id="custom_sub"), config=cfg
    )
    v2_router = store.resolve("router", "custom_sub").version
    assert v2_router != v1_router
    assert out2["prompt_versions"] == {"router": v2_router, "responder": v_responder}


@pytest.mark.asyncio
async def test_reasoner_resolves_tool_block_and_records_versions(tmp_path: Path) -> None:
    platform_dir = tmp_path / "platform"
    platform_dir.mkdir(parents=True)
    (platform_dir / "default.md").write_text("Default rules.", encoding="utf-8")
    (platform_dir / "persona.md").write_text("Persona rules.", encoding="utf-8")
    (platform_dir / "wizard_block.md").write_text("Name: [[agent_name]]", encoding="utf-8")
    (platform_dir / "tool_block.md").write_text(
        "REASONER TOOLS: [[tool_ids]]", encoding="utf-8"
    )

    store = FilePromptStore(tmp_path)
    llm = _FakeLLM('{"confidence": 0.9, "citations": [], "answer": "Here you go."}')
    registry = _FakeRegistry((_sample_tool(),))
    node = make_reasoner_node(llm=llm, prompt_store=store, tool_registry=registry)

    from felops.domain.retrieval_types import RetrievedChunk

    state = _make_state("What is your refund policy?").model_copy(
        update={
            "route": "question",
            "retrieved_context": [
                RetrievedChunk(
                    chunk_id="c1",
                    source_id="s1",
                    content="Refunds within 30 days.",
                    score=0.9,
                )
            ],
            "prompt_versions": {"router": "sha256:0000"},
        }
    )
    update = await node(state)

    assert "REASONER TOOLS: orders.get" in llm.requests[0].messages[0].content
    assert update["prompt_versions"] == {
        "router": "sha256:0000",
        "default": store.resolve("default", "customer_support").version,
        "persona": store.resolve("persona", "customer_support").version,
        "wizard_block": store.resolve("wizard_block", "customer_support").version,
        "tool_block": store.resolve("tool_block", "customer_support").version,
    }


@pytest.mark.asyncio
async def test_reasoner_omits_tool_block_version_on_clarification_only(tmp_path: Path) -> None:
    platform_dir = tmp_path / "platform"
    platform_dir.mkdir(parents=True)
    (platform_dir / "default.md").write_text("Default rules.", encoding="utf-8")
    (platform_dir / "tool_block.md").write_text(
        "REASONER TOOLS: [[tool_ids]]", encoding="utf-8"
    )

    store = FilePromptStore(tmp_path)
    llm = _FakeLLM(
        '{"confidence": 0.9, "citations": [], "needs_clarification": true, '
        '"answer": "Which order ID?"}'
    )
    registry = _FakeRegistry((_sample_tool(),))
    node = make_reasoner_node(llm=llm, prompt_store=store, tool_registry=registry)

    state = _make_state("Check my order").model_copy(
        update={
            "route": "task",
            "retrieved_context": [],
            "prompt_versions": {"router": "sha256:0000"},
        }
    )
    update = await node(state)

    assert "tool_block" not in update["prompt_versions"]
    assert "default" in update["prompt_versions"]


@pytest.mark.asyncio
async def test_planner_tool_block_renders_none_and_skips_empty_render(tmp_path: Path) -> None:
    platform_dir = tmp_path / "platform"
    platform_dir.mkdir(parents=True)
    (platform_dir / "planner.md").write_text("Plan.", encoding="utf-8")
    (platform_dir / "planner_tool_block.md").write_text("TOOLS:\n[[tools_list]]", encoding="utf-8")

    store = FilePromptStore(tmp_path)
    llm = _FakeLLM('{"steps": []}')
    registry = _FakeRegistry(())
    planner = Planner(llm=llm, tool_registry=registry, prompt_store=store)
    req = PlanRequest(
        workspace_id="ws-1",
        agent_id="agent-1",
        sub_agent_id="customer_support",
        user_message="What is the policy?",
        agent_config=AgentConfig(name="Acme"),
        has_retriever=True,
    )
    res_none = await planner.plan(req)
    assert "TOOLS:\n(none)" in llm.requests[0].messages[0].content
    assert "planner_tool_block" in res_none.prompt_versions

    # Template with only unknown slot drops to "" -> fallback used, hash NOT recorded.
    (platform_dir / "planner_tool_block.md").write_text("[[bogus]]", encoding="utf-8")
    res_fallback = await planner.plan(req)
    assert "Available Effective Tools:\n(none)" in llm.requests[1].messages[0].content
    assert "planner_tool_block" not in res_fallback.prompt_versions


@pytest.mark.asyncio
async def test_nodes_fallback_cleanly_without_prompt_store() -> None:
    router_update = make_router_node(prompt_store=None)(_make_state("Hi"))
    assert router_update["route"] == "greeting"
    assert "prompt_versions" not in router_update

    responder_update = make_responder_node(llm_configured=False, prompt_store=None)(
        _make_state("Hi")
    )
    assert "prompt_versions" not in responder_update

    llm = _FakeLLM('{"steps": []}')
    planner = Planner(llm=llm, tool_registry=_FakeRegistry(()), prompt_store=None)
    req = PlanRequest(
        workspace_id="ws-1",
        agent_id="agent-1",
        sub_agent_id="customer_support",
        user_message="Policy?",
        agent_config=AgentConfig(name="Acme"),
        has_retriever=True,
    )
    plan_res = await planner.plan(req)
    assert plan_res.prompt_versions == {}


@pytest.mark.asyncio
async def test_graph_does_not_leak_previous_turn_prompt_versions(tmp_path: Path) -> None:
    platform_dir = tmp_path / "platform"
    platform_dir.mkdir(parents=True)
    (platform_dir / "router.md").write_text("platform router", encoding="utf-8")
    (platform_dir / "responder.md").write_text("platform responder", encoding="utf-8")

    store = FilePromptStore(tmp_path)
    graph = build_graph(prompt_store=store)
    cfg = make_thread_config("ws-1", "conv-reset")

    out1: dict[str, Any] = await graph.ainvoke(
        _make_state("hello", prompt_versions={"planner": "sha256:stale", "tool_block": "sha256:x"}),
        config=cfg,
    )
    assert set(out1["prompt_versions"].keys()) == {"router", "responder"}


@pytest.mark.asyncio
async def test_graph_accumulates_prompt_version_history_across_turns(tmp_path: Path) -> None:
    platform_dir = tmp_path / "platform"
    platform_dir.mkdir(parents=True)
    (platform_dir / "router.md").write_text("router v1", encoding="utf-8")
    (platform_dir / "responder.md").write_text("responder v1", encoding="utf-8")

    store = FilePromptStore(tmp_path)
    graph = build_graph(prompt_store=store)
    cfg = make_thread_config("ws-1", "conv-history")

    out1: dict[str, Any] = await graph.ainvoke(_make_state("hello"), config=cfg)
    v1_router = store.resolve("router", "customer_support").version
    v_responder = store.resolve("responder", "customer_support").version
    assert out1["prompt_versions"] == {"router": v1_router, "responder": v_responder}
    assert len(out1["prompt_version_history"]) == 1
    assert out1["prompt_version_history"][0]["versions"] == {
        "router": v1_router,
        "responder": v_responder,
    }

    (platform_dir / "router.md").write_text("router v2", encoding="utf-8")
    out2: dict[str, Any] = await graph.ainvoke(_make_state("hello again"), config=cfg)
    v2_router = store.resolve("router", "customer_support").version
    assert v2_router != v1_router
    assert out2["prompt_versions"] == {"router": v2_router, "responder": v_responder}
    assert len(out2["prompt_version_history"]) == 2
    assert out2["prompt_version_history"][0]["versions"]["router"] == v1_router
    assert out2["prompt_version_history"][1]["versions"]["router"] == v2_router
    final_events = [
        ev for ev in out2["execution_trace"] if ev.event_type == EventType.MESSAGE_FINAL.value
    ]
    assert set(final_events[-1].data.keys()) == {"message_id", "text", "citations"}


@pytest.mark.asyncio
async def test_reasoner_omits_tool_block_hash_on_tool_use_failed_retry(tmp_path: Path) -> None:
    platform_dir = tmp_path / "platform"
    platform_dir.mkdir(parents=True)
    (platform_dir / "default.md").write_text("Default rules.", encoding="utf-8")
    (platform_dir / "tool_block.md").write_text("REASONER TOOLS: [[tool_ids]]", encoding="utf-8")

    class _RetryingLLM:
        def __init__(self) -> None:
            self.calls = 0
            self.capabilities = ProviderCaps(json_mode=True, tools=True, max_ctx=8192)

        async def complete(self, request: LLMRequest) -> LLMResponse:
            self.calls += 1
            if self.calls == 1:
                raise LLMError("tool_use_failed", code="tool_use_failed", retryable=False)
            return LLMResponse(
                text='{"confidence": 0.9, "citations": [], "answer": "Answered without tools."}',
                finish_reason="stop",
            )

        def stream(self, request: LLMRequest):
            async def _gen():
                yield await self.complete(request)

            return _gen()

    from felops.domain.retrieval_types import RetrievedChunk

    store = FilePromptStore(tmp_path)
    llm = _RetryingLLM()
    registry = _FakeRegistry((_sample_tool(),))
    node = make_reasoner_node(llm=llm, prompt_store=store, tool_registry=registry)

    state = _make_state("What is your refund policy?").model_copy(
        update={
            "route": "question",
            "retrieved_context": [
                RetrievedChunk(
                    chunk_id="c1",
                    source_id="s1",
                    content="Refunds within 30 days.",
                    score=0.9,
                )
            ],
            "prompt_versions": {"router": "sha256:0000"},
        }
    )
    update = await node(state)

    assert llm.calls == 2
    assert "default" in update["prompt_versions"]
    assert "tool_block" not in update["prompt_versions"]


@pytest.mark.asyncio
async def test_wizard_block_omitted_when_rendered_empty(tmp_path: Path) -> None:
    platform_dir = tmp_path / "platform"
    platform_dir.mkdir(parents=True)
    (platform_dir / "default.md").write_text("Default rules.", encoding="utf-8")
    (platform_dir / "planner.md").write_text("Plan.", encoding="utf-8")
    (platform_dir / "wizard_block.md").write_text("Name: [[agent_name]]", encoding="utf-8")

    store = FilePromptStore(tmp_path)
    blank_config = AgentConfig(name="")

    planner = Planner(
        llm=_FakeLLM('{"steps": []}'), tool_registry=_FakeRegistry(()), prompt_store=store
    )
    req = PlanRequest(
        workspace_id="ws-1",
        agent_id="agent-1",
        sub_agent_id="customer_support",
        user_message="Policy?",
        agent_config=blank_config,
        has_retriever=True,
    )
    plan_res = await planner.plan(req)
    assert "planner" in plan_res.prompt_versions
    assert "wizard_block" not in plan_res.prompt_versions

    from felops.domain.retrieval_types import RetrievedChunk

    reasoner_node = make_reasoner_node(
        llm=_FakeLLM('{"confidence": 0.9, "citations": [], "answer": "Ok."}'),
        prompt_store=store,
    )
    state = _make_state("Policy?").model_copy(
        update={
            "agent_config": blank_config,
            "route": "question",
            "retrieved_context": [
                RetrievedChunk(chunk_id="c1", source_id="s1", content="30 days.", score=0.9)
            ],
        }
    )
    update = await reasoner_node(state)
    assert "default" in update["prompt_versions"]
    assert "wizard_block" not in update["prompt_versions"]

    # Non-blank config but template with only an unknown slot renders empty -> omitted.
    (platform_dir / "wizard_block.md").write_text("Ignore: [[bogus]]", encoding="utf-8")
    plan_res_unknown = await planner.plan(
        req.model_copy(update={"agent_config": AgentConfig(name="Acme")})
    )
    assert "wizard_block" not in plan_res_unknown.prompt_versions


def test_router_skips_prompt_resolution_in_human_control() -> None:
    calls: list[tuple[str, str | None]] = []

    class _SpyPromptStore:
        def resolve(self, name: str, sub_agent_id: str | None = None):
            calls.append((name, sub_agent_id))
            raise AssertionError("resolve must not be called in human_control mode")

    node = make_router_node(prompt_store=_SpyPromptStore())
    state = _make_state("Help me").model_copy(update={"conversation_mode": "human_control"})
    update = node(state)

    assert update == {"route": "human_control"}
    assert calls == []


def test_tool_block_template_matches_embedded_fallback() -> None:
    store = FilePromptStore(_REPO_PROMPTS)
    resolved = store.resolve("tool_block", "customer_support")
    specs = (
        _sample_tool(),
        _sample_tool().model_copy(update={"tool_id": "refunds.create"}),
    )
    tool_ids = ", ".join(spec.tool_id for spec in specs)
    rendered = render_slots(resolved.template, {"tool_ids": tool_ids}, label="tool_block")
    assert rendered == _format_tool_use_instruction(specs)


@pytest.mark.asyncio
async def test_router_and_responder_combined_conversation_manager_and_prompt_store_active() -> None:
    store = FilePromptStore(_REPO_PROMPTS)
    manager = ConversationManager(InMemoryConversationRepository())
    ctx = WorkspaceContext(workspace_id="ws-1")
    await manager.get_or_create_thread(ctx, "conv-combined", agent_id="agent-1")

    expected_router_version = store.resolve("router", "customer_support").version
    expected_responder_version = store.resolve("responder", "customer_support").version

    router_node = make_router_node(manager, prompt_store=store)
    router_state = _make_state("What is your refund policy?").model_copy(
        update={"conversation_id": "conv-combined"}
    )
    router_update = await router_node(router_state)

    assert router_update["route"] == "question"
    assert router_update["conversation_mode"] == "active"
    assert router_update["sub_agent_id"] == "customer_support"
    assert router_update["prompt_versions"] == {"router": expected_router_version}

    responder_node = make_responder_node(
        llm_configured=True,
        prompt_store=store,
        conversation_manager=manager,
    )
    responder_state = router_state.model_copy(
        update={
            "prompt_versions": router_update["prompt_versions"],
            "draft_answer": "Here is the answer.",
        }
    )
    responder_update = await responder_node(responder_state)

    assert responder_update["conversation_mode"] == "active"
    assert responder_update["sub_agent_id"] == "customer_support"
    assert responder_update["prompt_versions"] == {
        "router": expected_router_version,
        "responder": expected_responder_version,
    }
    assert len(responder_update["prompt_version_history"]) == 1
    history_entry = responder_update["prompt_version_history"][0]
    assert history_entry["sub_agent_id"] == "customer_support"
    assert history_entry["versions"] == {
        "router": expected_router_version,
        "responder": expected_responder_version,
    }
    assert any(
        ev.event_type == EventType.MESSAGE_FINAL.value
        for ev in responder_update["execution_trace"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "silent_mode",
    [ConversationMode.HUMAN_CONTROL, ConversationMode.CLOSED],
)
async def test_router_and_responder_combined_skip_prompt_store_in_silent_modes(
    silent_mode: ConversationMode,
) -> None:
    calls: list[tuple[str, str | None]] = []

    class _SpyPromptStore:
        def resolve(self, name: str, sub_agent_id: str | None = None):
            calls.append((name, sub_agent_id))
            raise AssertionError(f"resolve must not be called in {silent_mode.value} mode")

    manager = ConversationManager(InMemoryConversationRepository())
    ctx = WorkspaceContext(workspace_id="ws-1")
    await manager.set_mode(ctx, "conv-silent", silent_mode, actor="ops-1", agent_id="agent-1")

    state = _make_state("Please help me").model_copy(
        update={
            "conversation_id": "conv-silent",
            "conversation_mode": "active",
        }
    )

    router_node = make_router_node(manager, prompt_store=_SpyPromptStore())
    router_update = await router_node(state)
    assert router_update == {
        "route": "human_control",
        "conversation_mode": silent_mode.value,
        "sub_agent_id": "customer_support",
    }
    assert calls == []

    responder_node = make_responder_node(
        llm_configured=True,
        prompt_store=_SpyPromptStore(),
        conversation_manager=manager,
    )
    responder_update = await responder_node(state)
    assert responder_update == {
        "conversation_mode": silent_mode.value,
        "handoff": None,
        "sub_agent_id": "customer_support",
    }
    assert calls == []
