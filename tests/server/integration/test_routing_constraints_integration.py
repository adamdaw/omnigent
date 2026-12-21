"""End-to-end integration tests for WS2 hard routing constraint enforcement.

Covers server HTTP routes and first-message child orchestration paths:
- Persisted child routing constraints surviving into ``orchestration.py``
  ``route_session_harness`` calls (preventing prohibited reroutes and
  aborting before any message is delivered to the runner).
- Distinct handling of hard-constraint rejections vs ordinary router outages.
- ``POST /v1/sessions/{id}/hooks/route-subagent`` enforcing hard constraints
  even when ``subagent_routing_override`` is off (and rejecting missing sessions).
- Create-time validation and post-create immutability of
  ``ROUTING_CONSTRAINTS_LABEL_KEY``.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from omnigent.errors import OmnigentError
from omnigent.runner.subagent_routing import (
    ROUTING_CONSTRAINTS_LABEL_KEY,
    encode_routing_constraints_label,
)
from omnigent.server.routes._sessions import orchestration as orchestration_module
from omnigent.server.routing_constraints import RoutingConstraints
from omnigent.server.schemas import SessionEventInput
from omnigent.server.smart_routing import RoutingResult
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore
from tests.server.helpers import FakeCaps, FakeRoutingClient, create_test_agent

pytestmark = pytest.mark.asyncio


def _recording_runner_client(recorded: list[dict[str, Any]]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/events"):
            recorded.append(json.loads(request.content))
            return httpx.Response(202, json={"queued": True})
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={
                    "workers": [
                        {
                            "worker": "codex",
                            "harness": "codex-native",
                            "models": ["system.ai.gpt-5-5", "system.ai.gpt-5-4"],
                        },
                        {
                            "worker": "claude_code",
                            "harness": "claude-native",
                            "models": ["system.ai.claude-sonnet-5"],
                        },
                    ]
                },
            )
        return httpx.Response(200, json={})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://runner")


async def _create_parent_and_constrained_child(
    client: httpx.AsyncClient,
    db_uri: str,
    *,
    agent_name: str,
    child_harness: str | None = "codex-native",
    child_model: str | None = "system.ai.gpt-5-5",
    constraints: RoutingConstraints,
) -> tuple[dict[str, Any], Any, SqlAlchemyConversationStore]:
    agent = await create_test_agent(client, name=agent_name)
    resp = await client.post(
        "/v1/sessions",
        json={"agent_id": agent["id"], "cost_control_mode_override": "on"},
    )
    assert resp.status_code == 201, resp.text
    parent = resp.json()
    conv_store = SqlAlchemyConversationStore(db_uri)
    child = conv_store.create_conversation(
        kind="sub_agent",
        title="codex:review-1",
        parent_conversation_id=parent["id"],
        agent_id=agent["id"],
        labels={ROUTING_CONSTRAINTS_LABEL_KEY: encode_routing_constraints_label(constraints)},
    )
    updates: dict[str, Any] = {}
    if child_model is not None:
        updates["model_override"] = child_model
    if child_harness is not None:
        updates["harness_override"] = child_harness
    if updates:
        child = conv_store.update_conversation(child.id, **updates)
    return parent, child, conv_store


async def test_child_reroute_cannot_select_excluded_model_and_aborts_before_delivery(
    client: httpx.AsyncClient,
    db_uri: str,
) -> None:
    # Allowed inherited model A (gpt-5-5); hard constraint forbids model B (gpt-5-4).
    constraints = RoutingConstraints(disallowed_models=frozenset({"system.ai.gpt-5-4"}))
    _parent, child, conv_store = await _create_parent_and_constrained_child(
        client,
        db_uri,
        agent_name="ws2-reroute-exclude",
        child_harness="codex-native",
        child_model="system.ai.gpt-5-5",
        constraints=constraints,
    )
    # Rogue router ignores filtered menu and returns excluded model B.
    rogue_client = FakeRoutingClient(
        RoutingResult(model="system.ai.gpt-5-4", rationale="cheaper", harness="codex-native")
    )
    caps = FakeCaps(routing_client=rogue_client)
    body = SessionEventInput(
        type="message",
        data={"role": "user", "content": [{"type": "input_text", "text": "review patch"}]},
    )
    forwarded: list[dict[str, Any]] = []
    with patch("omnigent.runtime._globals._caps", new=caps):
        async with _recording_runner_client(forwarded) as runner_client:
            with pytest.raises(OmnigentError, match="Routing constraint violation"):
                await orchestration_module._forward_event_to_runner(
                    child.id,
                    child,
                    body,
                    conv_store,
                    runner_client,
                )

    # Model B must never execute and no child message may be delivered.
    assert forwarded == []
    refreshed = conv_store.get_conversation(child.id)
    assert refreshed is not None
    assert refreshed.model_override == "system.ai.gpt-5-5"


async def test_child_routing_no_eligible_worker_aborts_instead_of_falling_back(
    client: httpx.AsyncClient,
    db_uri: str,
) -> None:
    # Constraints forbid all codex-compatible vendors (GPT, GLM, Kimi), leaving
    # zero eligible workers; router outage fallback must NOT run.
    constraints = RoutingConstraints(
        disallowed_vendors=frozenset({"openai", "zai", "moonshot"})
    )
    _parent, child, conv_store = await _create_parent_and_constrained_child(
        client,
        db_uri,
        agent_name="ws2-no-eligible",
        child_harness="codex-native",
        child_model="system.ai.gpt-5-5",
        constraints=constraints,
    )
    router = FakeRoutingClient(
        RoutingResult(model="system.ai.gpt-5-5", rationale="unused", harness="codex-native")
    )
    caps = FakeCaps(routing_client=router)
    body = SessionEventInput(
        type="message",
        data={"role": "user", "content": [{"type": "input_text", "text": "retry fix"}]},
    )
    forwarded: list[dict[str, Any]] = []
    with patch("omnigent.runtime._globals._caps", new=caps):
        async with _recording_runner_client(forwarded) as runner_client:
            with pytest.raises(OmnigentError, match="No eligible worker"):
                await orchestration_module._forward_event_to_runner(
                    child.id,
                    child,
                    body,
                    conv_store,
                    runner_client,
                )

    assert router.calls == []
    assert forwarded == []


async def test_child_router_outage_allows_compliant_inherited_model_but_blocks_violating_default(
    client: httpx.AsyncClient,
    db_uri: str,
) -> None:
    # 1. Compliant inherited model A (gpt-5-5) + router outage -> allowed on A.
    constraints_ok = RoutingConstraints(disallowed_models=frozenset({"system.ai.gpt-5-4"}))
    _parent, child_ok, conv_store = await _create_parent_and_constrained_child(
        client,
        db_uri,
        agent_name="ws2-outage-ok",
        child_harness="codex-native",
        child_model="system.ai.gpt-5-5",
        constraints=constraints_ok,
    )
    body = SessionEventInput(
        type="message",
        data={"role": "user", "content": [{"type": "input_text", "text": "implement fix"}]},
    )
    forwarded_ok: list[dict[str, Any]] = []
    with patch("omnigent.runtime._globals._caps", new=FakeCaps(routing_client=None)):
        async with _recording_runner_client(forwarded_ok) as runner_client:
            await orchestration_module._forward_event_to_runner(
                child_ok.id,
                child_ok,
                body,
                conv_store,
                runner_client,
            )
    assert len(forwarded_ok) == 1
    assert forwarded_ok[0]["model_override"] == "system.ai.gpt-5-5"

    # 2. Unresolved model=None + router outage under disallowed_models -> aborted before delivery.
    _parent2, child_none, _ = await _create_parent_and_constrained_child(
        client,
        db_uri,
        agent_name="ws2-outage-fail-closed",
        child_harness="codex-native",
        child_model=None,
        constraints=constraints_ok,
    )
    forwarded_bad: list[dict[str, Any]] = []
    with patch("omnigent.runtime._globals._caps", new=FakeCaps(routing_client=None)):
        async with _recording_runner_client(forwarded_bad) as runner_client:
            with pytest.raises(OmnigentError, match="Routing constraint violation"):
                await orchestration_module._forward_event_to_runner(
                    child_none.id,
                    child_none,
                    body,
                    conv_store,
                    runner_client,
                )
    assert forwarded_bad == []


async def test_route_subagent_http_enforces_hard_constraints_when_routing_disabled(
    client: httpx.AsyncClient,
    db_uri: str,
) -> None:
    agent = await create_test_agent(client, name="ws2-routing-off-hook")
    resp = await client.post(
        "/v1/sessions",
        json={"agent_id": agent["id"], "subagent_routing_override": "off"},
    )
    assert resp.status_code == 201, resp.text
    session_id = resp.json()["id"]

    # Violating same-vendor review is denied even though subagent routing is disabled.
    deny_resp = await client.post(
        f"/v1/sessions/{session_id}/hooks/route-subagent",
        json={
            "harness": "claude-native",
            "parent_model": "claude-sonnet-5",
            "purpose": "review",
            "routing_constraints": {"implementer_model": "claude-opus-5-5"},
        },
    )
    assert deny_resp.status_code == 200, deny_resp.text
    deny_body = deny_resp.json()
    assert deny_body["action"] == "deny"
    assert "reviewer_independence" in deny_body["rationale"]

    # Compliant cross-vendor review is allowed when subagent routing is disabled.
    allow_resp = await client.post(
        f"/v1/sessions/{session_id}/hooks/route-subagent",
        json={
            "harness": "codex-native",
            "requested_model": "gpt-6-astra",
            "purpose": "review",
            "routing_constraints": {"implementer_model": "claude-opus-5-5"},
        },
    )
    assert allow_resp.status_code == 200, allow_resp.text
    assert allow_resp.json()["action"] == "allow"

    # Missing session id is rejected at access/lookup check (404).
    missing_resp = await client.post(
        "/v1/sessions/conv_does_not_exist/hooks/route-subagent",
        json={
            "harness": "claude-native",
            "parent_model": "claude-sonnet-5",
            "purpose": "review",
            "routing_constraints": {"implementer_model": "claude-opus-5-5"},
        },
    )
    assert missing_resp.status_code == 404, missing_resp.text


async def test_routing_constraints_label_validated_at_create_and_immutable_on_patch(
    client: httpx.AsyncClient,
) -> None:
    agent = await create_test_agent(client, name="ws2-label-guard")

    # Malformed JSON constraint label is rejected at session creation.
    bad_create = await client.post(
        "/v1/sessions",
        json={
            "agent_id": agent["id"],
            "labels": {ROUTING_CONSTRAINTS_LABEL_KEY: "{not-json"},
        },
    )
    assert bad_create.status_code == 400

    # Valid constraint label succeeds at creation.
    valid_label = encode_routing_constraints_label(
        RoutingConstraints(
            disallowed_vendors=frozenset({"anthropic"}),
            disallowed_models=frozenset({"system.ai.gpt-5-4"}),
        )
    )
    ok_create = await client.post(
        "/v1/sessions",
        json={
            "agent_id": agent["id"],
            "harness_override": "codex-native",
            "model_override": "system.ai.gpt-5-5",
            "labels": {ROUTING_CONSTRAINTS_LABEL_KEY: valid_label},
        },
    )
    assert ok_create.status_code == 201, ok_create.text
    session_id = ok_create.json()["id"]

    # Attempting to overwrite or clear constraints via PATCH is rejected.
    patch_overwrite = await client.patch(
        f"/v1/sessions/{session_id}",
        json={"labels": {ROUTING_CONSTRAINTS_LABEL_KEY: "{}"}},
    )
    assert patch_overwrite.status_code == 400
    patch_clear = await client.patch(
        f"/v1/sessions/{session_id}",
        json={"labels": {ROUTING_CONSTRAINTS_LABEL_KEY: ""}},
    )
    assert patch_clear.status_code == 400

    # PATCH model_override to a disallowed vendor or model is rejected before mutation.
    patch_bad_vendor = await client.patch(
        f"/v1/sessions/{session_id}",
        json={"model_override": "claude-sonnet-5"},
    )
    assert patch_bad_vendor.status_code == 400
    patch_bad_model = await client.patch(
        f"/v1/sessions/{session_id}",
        json={"model_override": "system.ai.gpt-5-4"},
    )
    assert patch_bad_model.status_code == 400
    # Clearing model_override to None (default) also fails closed when disallowed_models is active.
    patch_reset = await client.patch(
        f"/v1/sessions/{session_id}",
        json={"model_override": "reset"},
    )
    assert patch_reset.status_code == 400
    # Allowed model switch succeeds.
    patch_ok = await client.patch(
        f"/v1/sessions/{session_id}",
        json={"model_override": "gpt-6-astra"},
    )
    assert patch_ok.status_code == 200, patch_ok.text
    assert patch_ok.json()["model_override"] == "gpt-6-astra"


async def test_native_terminal_dispatch_enforces_persisted_constraints(
    client: httpx.AsyncClient,
    db_uri: str,
) -> None:
    constraints = RoutingConstraints(disallowed_models=frozenset({"system.ai.gpt-5-4"}))
    _parent, child, conv_store = await _create_parent_and_constrained_child(
        client,
        db_uri,
        agent_name="ws2-native-dispatch",
        child_harness="codex-native",
        child_model="system.ai.gpt-5-5",
        constraints=constraints,
    )
    # Match parent harness family so native child routing actually invokes the router.
    conv_store.update_conversation(_parent["id"], harness_override="codex-native")
    # Rogue router ignores filtered menu and returns disallowed gpt-5-4.
    rogue_client = FakeRoutingClient(
        RoutingResult(model="system.ai.gpt-5-4", rationale="cheaper", harness="codex-native")
    )
    caps = FakeCaps(routing_client=rogue_client)
    body = SessionEventInput(
        type="message",
        data={"role": "user", "content": [{"type": "input_text", "text": "review diff"}]},
    )
    native_forwards: list[Any] = []

    async def fake_forward_native(*args: Any, **kwargs: Any) -> None:
        native_forwards.append((args, kwargs))

    async with _recording_runner_client([]) as runner_client:
        with (
            patch("omnigent.runtime._globals._caps", new=caps),
            patch.object(orchestration_module, "_is_native_terminal_session", return_value=True),
            patch.object(
                orchestration_module, "_native_pane_harness", return_value="codex-native"
            ),
            patch.object(
                orchestration_module, "_get_runner_client", return_value=runner_client
            ),
            patch.object(
                orchestration_module,
                "_native_turn_catalog",
                return_value=["system.ai.gpt-5-5", "system.ai.gpt-5-4"],
            ),
            patch.object(
                orchestration_module,
                "_forward_native_terminal_message",
                side_effect=fake_forward_native,
            ),
        ):
            with pytest.raises(OmnigentError, match="Routing constraint violation"):
                await orchestration_module._dispatch_session_event_to_runner_impl(
                    child.id,
                    child,
                    body,
                    conv_store,
                    runner_client,
                    agent_name=None,
                    file_store=None,
                    artifact_store=None,
                    native_terminal_ready=True,
                )

    assert native_forwards == []
    assert orchestration_module.pending_inputs.snapshot_for(child.id) == []
    refreshed = conv_store.get_conversation(child.id)
    assert refreshed is not None
    assert refreshed.model_override == "system.ai.gpt-5-5"

    # Routing-disabled native delivery validates the actual current model (conv.model_override),
    # not an unapplied body.model_override that _forward_native_terminal_message ignores.
    child_prohibited = conv_store.update_conversation(child.id, model_override="system.ai.gpt-5-4")
    masked_body = SessionEventInput(
        type="message",
        model_override="system.ai.gpt-5-5",
        data={"role": "user", "content": [{"type": "input_text", "text": "review diff"}]},
    )
    conv_store.update_conversation(_parent["id"], subagent_routing_override="off")
    async with _recording_runner_client([]) as runner_client:
        with (
            patch.object(orchestration_module, "_is_native_terminal_session", return_value=True),
            patch.object(
                orchestration_module, "_native_pane_harness", return_value="codex-native"
            ),
            patch.object(
                orchestration_module,
                "_forward_native_terminal_message",
                side_effect=fake_forward_native,
            ),
        ):
            with pytest.raises(OmnigentError, match="Routing constraint violation"):
                await orchestration_module._dispatch_session_event_to_runner_impl(
                    child_prohibited.id,
                    child_prohibited,
                    masked_body,
                    conv_store,
                    runner_client,
                    agent_name=None,
                    file_store=None,
                    artifact_store=None,
                    native_terminal_ready=True,
                )
    assert native_forwards == []
    assert orchestration_module.pending_inputs.snapshot_for(child.id) == []


async def test_route_turn_http_enforces_persisted_constraints(
    client: httpx.AsyncClient,
    db_uri: str,
) -> None:
    agent = await create_test_agent(client, name="ws2-route-turn-constraints")
    constraints = RoutingConstraints(disallowed_models=frozenset({"system.ai.gpt-5-4"}))
    resp = await client.post(
        "/v1/sessions",
        json={
            "agent_id": agent["id"],
            "harness_override": "codex-native",
            "model_override": "system.ai.gpt-5-5",
            "cost_control_mode_override": "on",
            "labels": {
                ROUTING_CONSTRAINTS_LABEL_KEY: encode_routing_constraints_label(constraints)
            },
        },
    )
    assert resp.status_code == 201, resp.text
    session_id = resp.json()["id"]

    # Rogue router returns excluded gpt-5-4 on bare-launch first TUI prompt -> denied, not pinned.
    rogue_client = FakeRoutingClient(
        RoutingResult(model="system.ai.gpt-5-4", rationale="cheaper", harness="codex-native")
    )
    caps = FakeCaps(routing_client=rogue_client)
    with patch("omnigent.runtime._globals._caps", new=caps):
        hook_resp = await client.post(
            f"/v1/sessions/{session_id}/hooks/route-turn",
            json={
                "harness": "codex-native",
                "prompt": "review auth changes",
                "model": "system.ai.gpt-5-5",
            },
        )
    assert hook_resp.status_code == 200, hook_resp.text
    body = hook_resp.json()
    assert body["action"] == "deny"
    assert "Routing constraint violation" in body["rationale"]

    conv_store = SqlAlchemyConversationStore(db_uri)
    refreshed = conv_store.get_conversation(session_id)
    assert refreshed is not None
    assert refreshed.model_override == "system.ai.gpt-5-5"

    # Subsequent turn on an already-routed constrained session stays non-terminal and
    # still denies if the user manually switched the live TUI to a prohibited model.
    from omnigent.runner.subagent_routing import ROUTING_DECISION_LABEL_KEY
    from omnigent.runner.turn_routing import TurnRouteRequest, make_server_relay_resolver

    conv_store.set_labels(session_id, {ROUTING_DECISION_LABEL_KEY: "dec_initial"})
    ok_turn = await client.post(
        f"/v1/sessions/{session_id}/hooks/route-turn",
        json={
            "harness": "codex-native",
            "prompt": "second prompt on allowed model",
            "model": "system.ai.gpt-5-5",
        },
    )
    assert ok_turn.status_code == 200
    assert ok_turn.json()["action"] == "allow"
    assert ok_turn.json()["terminal"] is False
    assert ok_turn.json()["constrained"] is True

    switched_bad = await client.post(
        f"/v1/sessions/{session_id}/hooks/route-turn",
        json={
            "harness": "codex-native",
            "prompt": "second prompt after manual /model switch",
            "model": "system.ai.gpt-5-4",
        },
    )
    assert switched_bad.status_code == 200
    assert switched_bad.json()["action"] == "deny"

    # Malformed persisted constraint label returns HTTP 200 action="deny" and survives
    # the runner relay verbatim (never degraded to allow).
    conv_store.set_labels(session_id, {ROUTING_CONSTRAINTS_LABEL_KEY: "{corrupt-json"})
    malformed_resp = await client.post(
        f"/v1/sessions/{session_id}/hooks/route-turn",
        json={
            "harness": "codex-native",
            "prompt": "turn on corrupt constraints",
            "model": "system.ai.gpt-5-5",
        },
    )
    assert malformed_resp.status_code == 200
    assert malformed_resp.json()["action"] == "deny"

    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmpdir:
        relay = make_server_relay_resolver(client, bridge_dir=Path(tmpdir), harness="codex-native")
        relayed = await relay(
            session_id,
            TurnRouteRequest(
                harness="codex-native",
                prompt="turn through relay on corrupt constraints",
                model="system.ai.gpt-5-5",
            ),
        )
    assert relayed.action == "deny"
    assert "Invalid persisted routing constraints" in relayed.rationale


async def test_native_smart_routing_create_ungatewayed_early_return_enforces_constraints() -> None:
    from types import SimpleNamespace

    constraints = RoutingConstraints(disallowed_models=frozenset({"gpt-6-astra"}))
    body = SimpleNamespace(
        host_id="host_1",
        smart_routing_message="review auth diff",
        model_override="gpt-6-astra",
        labels={ROUTING_CONSTRAINTS_LABEL_KEY: encode_routing_constraints_label(constraints)},
    )
    fake_host = SimpleNamespace(host_id="host_1", configured_harnesses={"codex-native": True})
    fake_request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(host_registry=None)))
    with (
        patch.object(orchestration_module, "_routing_host_for_create", return_value=fake_host),
        patch.object(
            orchestration_module,
            "_ungatewayed_native_harnesses",
            return_value=("codex-native",),
        ),
        patch.object(orchestration_module, "_oss_routing_available", return_value=False),
        patch.object(
            orchestration_module, "_non_gateway_external_available", return_value=False
        ),
    ):
        with pytest.raises(OmnigentError, match="Routing constraint violation"):
            await orchestration_module._resolve_native_smart_routing(
                body,  # type: ignore[arg-type]
                fake_request,  # type: ignore[arg-type]
                "alice@example.com",
            )
