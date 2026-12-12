"""``search_smuggling_guard`` through the real policy engine and stores.

The guard keeps its provenance in ``session_state``, which the engine persists
per conversation. These tests build a fresh engine for every event, as the
server does, and check that:

- state written at REQUEST and TOOL_RESULT survives into later TOOL_CALLs;
- a guard declared in the parent agent spec governs a sub-agent's
  conversation, and so does one attached to the root session;
- each conversation keeps its own evidence: the parent's retrieved values do
  not ground a child's query, and the child's do not ground the parent's.
"""

from __future__ import annotations

import pytest

from omnigent.entities import Conversation
from omnigent.policies.builtins.research import STATE_KEY
from omnigent.policies.registry import load_registry
from omnigent.policies.types import EvaluationContext, PolicyResult
from omnigent.runtime.policies.builder import build_policy_engine
from omnigent.spec.types import (
    AgentSpec,
    FunctionPolicySpec,
    FunctionRef,
    GuardrailsSpec,
    Phase,
    PolicyAction,
)
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore
from omnigent.stores.policy_store.sqlalchemy_store import SqlAlchemyPolicyStore

_HANDLER = "omnigent.policies.builtins.research.search_smuggling_guard"
_GUESS = {"name": "web_search", "arguments": {"query": "Widget Pro price $1,199"}}
_NEUTRAL = {"name": "web_search", "arguments": {"query": "Widget Pro price"}}


def _guard(mode: str = "enforce") -> FunctionPolicySpec:
    return FunctionPolicySpec(
        name="search_guard",
        on=None,
        function=FunctionRef(path=_HANDLER, arguments={"mode": mode}),
    )


def _bundle(*, parent_guard: bool) -> AgentSpec:
    """A supervisor with a ``worker`` sub-agent that declares no guardrails."""
    return AgentSpec(
        spec_version=1,
        name="supervisor",
        guardrails=GuardrailsSpec(policies=[_guard()]) if parent_guard else None,
        sub_agents=[AgentSpec(spec_version=1, name="worker")],
    )


def _child(store: SqlAlchemyConversationStore, root: Conversation) -> Conversation:
    return store.create_conversation(
        kind="sub_agent",
        parent_conversation_id=root.id,
        sub_agent_name="worker",
        title="worker:research",
    )


async def _evaluate(
    spec: AgentSpec,
    conversation: Conversation,
    store: SqlAlchemyConversationStore,
    ctx: EvaluationContext,
    policy_store: SqlAlchemyPolicyStore | None = None,
) -> PolicyResult:
    """Evaluate one event on a freshly built engine, as the server does."""
    engine = build_policy_engine(
        spec=spec,
        conversation_id=conversation.id,
        conversation_store=store,
        policy_store=policy_store,
    )
    return await engine.evaluate(ctx)


def _request(text: str) -> EvaluationContext:
    return EvaluationContext(
        phase=Phase.REQUEST, content={"user_content": text, "attachments": []}
    )


def _tool_call(content: dict[str, object]) -> EvaluationContext:
    return EvaluationContext(phase=Phase.TOOL_CALL, content=content, tool_name="web_search")


def _tool_result(output: str) -> EvaluationContext:
    return EvaluationContext(
        phase=Phase.TOOL_RESULT,
        content={"result": output},
        tool_name="web_search",
        request_data=_NEUTRAL,
    )


@pytest.mark.asyncio
async def test_state_persists_across_fresh_engines(
    conversation_store: SqlAlchemyConversationStore,
) -> None:
    spec = AgentSpec(
        spec_version=1, name="researcher", guardrails=GuardrailsSpec(policies=[_guard()])
    )
    conversation = conversation_store.create_conversation()

    await _evaluate(spec, conversation, conversation_store, _request("What does it cost?"))
    denied = await _evaluate(spec, conversation, conversation_store, _tool_call(_GUESS))
    assert denied.action == PolicyAction.DENY
    assert "$1,199" in denied.denial_message

    allowed = await _evaluate(spec, conversation, conversation_store, _tool_call(_NEUTRAL))
    assert allowed.action == PolicyAction.ALLOW
    await _evaluate(spec, conversation, conversation_store, _tool_result("Now $1,199 in stock"))
    grounded = await _evaluate(spec, conversation, conversation_store, _tool_call(_GUESS))
    assert grounded.action == PolicyAction.ALLOW, "retrieved evidence must ground the value"

    stored = conversation_store.get_conversation(conversation.id)
    assert stored is not None
    state = stored.session_state[STATE_KEY]
    assert state["denied_total"] == 1
    assert state["request_seen"] is True


@pytest.mark.asyncio
async def test_parent_spec_guard_governs_the_sub_agent(
    conversation_store: SqlAlchemyConversationStore,
) -> None:
    spec = _bundle(parent_guard=True)
    root = conversation_store.create_conversation()
    child = _child(conversation_store, root)

    engine = build_policy_engine(
        spec=spec, conversation_id=child.id, conversation_store=conversation_store
    )
    assert "search_guard" in [policy.spec.name for policy in engine.policies]

    await _evaluate(spec, child, conversation_store, _request("Research the Widget Pro."))
    denied = await _evaluate(spec, child, conversation_store, _tool_call(_GUESS))
    assert denied.action == PolicyAction.DENY


@pytest.mark.asyncio
async def test_root_session_guard_governs_the_sub_agent(
    conversation_store: SqlAlchemyConversationStore, db_uri: str
) -> None:
    """A guard attached to the root session (e.g. via sys_add_policy) is inherited."""
    load_registry()
    spec = _bundle(parent_guard=False)
    root = conversation_store.create_conversation()
    child = _child(conversation_store, root)
    policy_store = SqlAlchemyPolicyStore(db_uri)
    policy_store.create(
        policy_id="5e4a1b2c3d4e4f5a8b9c0d1e2f3a4b5c",
        session_id=root.id,
        name="session_search_guard",
        type="python",
        handler=_HANDLER,
        factory_params={"mode": "enforce"},
    )

    await _evaluate(spec, child, conversation_store, _request("Research it."), policy_store)
    denied = await _evaluate(spec, child, conversation_store, _tool_call(_GUESS), policy_store)
    assert denied.action == PolicyAction.DENY
    assert denied.deciding_policy == "session_search_guard"


@pytest.mark.asyncio
async def test_evidence_is_per_conversation(
    conversation_store: SqlAlchemyConversationStore,
) -> None:
    spec = _bundle(parent_guard=True)
    root = conversation_store.create_conversation()
    child = _child(conversation_store, root)

    await _evaluate(spec, root, conversation_store, _request("What does it cost?"))
    await _evaluate(spec, root, conversation_store, _tool_result("Now $1,199 in stock"))
    parent_call = await _evaluate(spec, root, conversation_store, _tool_call(_GUESS))
    assert parent_call.action == PolicyAction.ALLOW

    await _evaluate(spec, child, conversation_store, _request("Research the Widget Pro."))
    child_call = await _evaluate(spec, child, conversation_store, _tool_call(_GUESS))
    assert child_call.action == PolicyAction.DENY, (
        "the parent's evidence must not ground the child's query"
    )
    child_row = conversation_store.get_conversation(child.id)
    root_row = conversation_store.get_conversation(root.id)
    assert child_row is not None and root_row is not None
    assert child_row.session_state[STATE_KEY]["denied_total"] == 1
    assert root_row.session_state[STATE_KEY]["denied_total"] == 0


@pytest.mark.asyncio
async def test_without_a_declared_guard_nothing_is_checked(
    conversation_store: SqlAlchemyConversationStore,
) -> None:
    """No global enablement: an agent that does not declare it is unaffected."""
    spec = AgentSpec(spec_version=1, name="plain")
    conversation = conversation_store.create_conversation()
    await _evaluate(spec, conversation, conversation_store, _request("What does it cost?"))
    result = await _evaluate(spec, conversation, conversation_store, _tool_call(_GUESS))
    assert result.action == PolicyAction.ALLOW
    stored = conversation_store.get_conversation(conversation.id)
    assert stored is not None
    assert STATE_KEY not in stored.session_state


@pytest.mark.asyncio
async def test_child_evidence_does_not_ground_the_parent(
    conversation_store: SqlAlchemyConversationStore,
) -> None:
    """Reverse isolation: a sub-agent's retrieved values stay in its conversation."""
    spec = _bundle(parent_guard=True)
    root = conversation_store.create_conversation()
    child = _child(conversation_store, root)

    await _evaluate(spec, child, conversation_store, _request("Research the Widget Pro."))
    await _evaluate(spec, child, conversation_store, _tool_result("Now $1,199 in stock"))
    child_call = await _evaluate(spec, child, conversation_store, _tool_call(_GUESS))
    assert child_call.action == PolicyAction.ALLOW

    await _evaluate(spec, root, conversation_store, _request("What does it cost?"))
    parent_call = await _evaluate(spec, root, conversation_store, _tool_call(_GUESS))
    assert parent_call.action == PolicyAction.DENY, (
        "the child's evidence must not ground the parent's query"
    )
