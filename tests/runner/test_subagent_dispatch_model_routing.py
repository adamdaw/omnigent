"""``sys_session_send`` tags an explicit model, validates availability, and reports routing."""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from omnigent.models.model_catalog import ModelEntry, ModelListing
from omnigent.runner import tool_dispatch
from omnigent.runner.subagent_routing import EXPLICIT_MODEL_LABEL_KEY

PARENT_ID = "conv_parent"
CHILD_ID = "conv_child"


@pytest.fixture(autouse=True)
def _disable_harness_cli_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests on model routing/validation rather than host CLI availability."""
    monkeypatch.setattr(
        "omnigent.onboarding.harness_install.missing_harness_cli",
        lambda _harness: None,
    )


def _decision(picked: str, *, applied: bool = True, model: str | None = None) -> dict[str, Any]:
    """A ``model_routing`` object as the message POST response carries it."""
    return {"picked_model": picked, "applied": applied, "model": model or picked}


def _server(
    created: list[dict[str, Any]],
    event_response: dict[str, Any] | bytes,
    *,
    child_id: str = CHILD_ID,
    child_title: str = "codex:worker",
    metadata_status: int = 200,
) -> httpx.AsyncClient:
    """Mock server: the message POST answers *event_response*."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path == "/v1/sessions":
            created.append(json.loads(request.content))
            return httpx.Response(201, json={"id": child_id})
        if request.method == "POST" and path.endswith("/events"):
            if isinstance(event_response, bytes):
                return httpx.Response(202, content=event_response)
            return httpx.Response(202, json=event_response)
        if request.method == "GET" and path == f"/v1/sessions/{child_id}":
            return httpx.Response(
                metadata_status,
                json={
                    "parent_session_id": PARENT_ID,
                    "title": child_title,
                    "model_override": None,
                    "labels": {},
                },
            )
        if request.method == "GET" and path == f"/v1/sessions/{PARENT_ID}":
            return httpx.Response(200, json={"agent_id": "agent_parent"})
        if request.method == "GET" and "child_sessions" in path:
            return httpx.Response(
                200, json={"data": [{"id": child_id, "title": child_title}], "has_more": False}
            )
        return httpx.Response(200, json={})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://server")


async def _dispatch(
    client: httpx.AsyncClient,
    *,
    agent: str = "codex",
    harness: str | None = None,
    title: str | None = None,
    **dispatch_args: Any,
) -> dict[str, Any]:
    raw = await _dispatch_raw(client, agent=agent, harness=harness, title=title, **dispatch_args)
    return json.loads(raw)


async def _dispatch_raw(
    client: httpx.AsyncClient,
    *,
    agent: str = "codex",
    harness: str | None = None,
    title: str | None = None,
    **dispatch_args: Any,
) -> str:
    exec_type = "omnigent" if harness is not None else agent
    exec_cfg = {"harness": harness} if harness is not None else {}
    spec = SimpleNamespace(
        sub_agents=[
            SimpleNamespace(
                name=agent,
                id=f"agent_{agent}",
                executor=SimpleNamespace(type=exec_type, config=exec_cfg, model=None),
            )
        ]
    )
    return await tool_dispatch._execute_subagent_tool(
        {
            "agent": agent,
            **({"title": title} if title is not None else {}),
            "args": {"input": "do it", **dispatch_args},
        },
        server_client=client,
        conversation_id=PARENT_ID,
        agent_spec=spec,  # type: ignore[arg-type]
        session_inbox=asyncio.Queue(),
    )


@pytest.mark.asyncio
async def test_explicit_model_is_tagged_and_routed_model_is_reported() -> None:
    created: list[dict[str, Any]] = []
    response = {"queued": True, "model_routing": _decision("gpt-5-6-luna")}
    async with _server(created, response) as client:
        handle = await _dispatch(client, model="gpt-6-astra")

    assert created[0]["model_override"] == "gpt-6-astra"
    assert created[0]["labels"][EXPLICIT_MODEL_LABEL_KEY] == "1"
    assert handle["model_routing"] == {
        "requested_model": "gpt-6-astra",
        "model": "gpt-5-6-luna",
        "routed": True,
        "picked_model": "gpt-5-6-luna",
    }


@pytest.mark.asyncio
async def test_unrouted_dispatch_has_no_routing_field_and_no_tag() -> None:
    created: list[dict[str, Any]] = []
    async with _server(created, {"queued": True}) as client:
        handle = await _dispatch(client)

    assert EXPLICIT_MODEL_LABEL_KEY not in created[0]["labels"]
    assert "model_routing" not in handle


@pytest.mark.asyncio
async def test_routing_with_no_named_model_reports_a_null_request() -> None:
    created: list[dict[str, Any]] = []
    async with _server(created, {"model_routing": _decision("glm-5-2")}) as client:
        handle = await _dispatch(client)

    assert handle["model_routing"] == {
        "requested_model": None,
        "model": "glm-5-2",
        "routed": True,
        "picked_model": "glm-5-2",
    }


@pytest.mark.asyncio
async def test_unapplied_pick_is_reported_as_not_routed() -> None:
    created: list[dict[str, Any]] = []
    response = {"model_routing": _decision("glm-5-2", applied=False, model="gpt-5-6-luna")}
    async with _server(created, response) as client:
        handle = await _dispatch(client)

    # The child still runs its inherited model; the pick is shown, not claimed.
    assert handle["model_routing"] == {
        "requested_model": None,
        "model": "gpt-5-6-luna",
        "routed": False,
        "picked_model": "glm-5-2",
    }


@pytest.mark.asyncio
async def test_unapplied_pick_on_an_unset_model_does_not_claim_a_model() -> None:
    created: list[dict[str, Any]] = []
    response = {"model_routing": {"picked_model": "glm-5-2", "applied": False, "model": None}}
    async with _server(created, response) as client:
        handle = await _dispatch(client)

    assert handle["model_routing"]["routed"] is False
    assert handle["model_routing"]["model"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event_response",
    [b"not json", b"[]", b'{"model_routing": "oops"}', b'{"model_routing": {"applied": true}}'],
)
async def test_malformed_response_does_not_fail_an_accepted_dispatch(
    event_response: bytes,
) -> None:
    async with _server([], event_response) as client:
        handle = await _dispatch(client)

    assert handle["status"] == "launching"
    assert "model_routing" not in handle


@pytest.mark.asyncio
async def test_metadata_read_failures_cannot_hide_or_fake_a_report() -> None:
    # Reports come from the POST response, so a failing child read changes nothing.
    child_id = f"conv_unreadable_{uuid.uuid4().hex[:8]}"
    response = {"model_routing": _decision("glm-5-2")}
    async with _server([], response, child_id=child_id, metadata_status=500) as client:
        handle = await _dispatch(client, title="worker")

    assert handle["model_routing"]["picked_model"] == "glm-5-2"


@pytest.mark.asyncio
async def test_routing_on_a_continuation_send_is_reported() -> None:
    child_id = f"conv_continued_{uuid.uuid4().hex[:8]}"
    response = {"model_routing": _decision("glm-5-2")}
    async with _server([], response, child_id=child_id) as client:
        handle = await _dispatch(client, title="worker")

    assert handle["model_routing"]["picked_model"] == "glm-5-2"
    assert handle["model_routing"]["routed"] is True


@pytest.mark.asyncio
async def test_a_continuation_the_server_did_not_route_reports_nothing() -> None:
    child_id = f"conv_unrouted_{uuid.uuid4().hex[:8]}"
    async with _server([], {"queued": True}, child_id=child_id) as client:
        handle = await _dispatch(client, title="worker")

    assert "model_routing" not in handle


@pytest.mark.asyncio
async def test_send_by_session_id_reports_routing() -> None:
    child_id = f"conv_by_id_{uuid.uuid4().hex[:8]}"
    response = {"model_routing": _decision("glm-5-2")}
    async with _server([], response, child_id=child_id) as client:
        raw = await tool_dispatch._send_to_existing_session(
            child_id, "continue", server_client=client, conversation_id=PARENT_ID
        )

    assert json.loads(raw)["model_routing"] == {
        "requested_model": None,
        "model": "glm-5-2",
        "routed": True,
        "picked_model": "glm-5-2",
    }


@pytest.mark.asyncio
async def test_send_by_session_id_without_a_decision_reports_nothing() -> None:
    child_id = f"conv_by_id_none_{uuid.uuid4().hex[:8]}"
    async with _server([], {"queued": True}, child_id=child_id) as client:
        raw = await tool_dispatch._send_to_existing_session(
            child_id, "continue", server_client=client, conversation_id=PARENT_ID
        )

    assert "model_routing" not in json.loads(raw)


@pytest.mark.asyncio
async def test_interleaved_sends_each_report_their_own_decision() -> None:
    # Both POSTs are in flight together while every child read shows a decision
    # label from elsewhere. Each handle reports its own response's decision only.
    suffix = uuid.uuid4().hex[:8]
    child_ids = {"a": f"conv_race_a_{suffix}", "b": f"conv_race_b_{suffix}"}
    both_posted = asyncio.Event()
    posted = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal posted
        path = request.url.path
        if request.method == "POST" and path.endswith("/events"):
            posted += 1
            if posted == 2:
                both_posted.set()
            await both_posted.wait()
            text = json.loads(request.content)["data"]["content"][0]["text"]
            return httpx.Response(202, json={"model_routing": _decision(f"pick-for-{text}")})
        if request.method == "GET" and path.startswith("/v1/sessions/conv_race_"):
            return httpx.Response(
                200,
                json={
                    "parent_session_id": PARENT_ID,
                    "title": "codex:worker",
                    "model_override": "someone-elses-pick",
                    "labels": {"omnigent.routing.decision_id": "dec_other"},
                },
            )
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://server"
    ) as client:
        first, second = await asyncio.gather(
            *(
                tool_dispatch._send_to_existing_session(
                    child_id, key, server_client=client, conversation_id=PARENT_ID
                )
                for key, child_id in child_ids.items()
            )
        )

    assert json.loads(first)["model_routing"]["picked_model"] == "pick-for-a"
    assert json.loads(second)["model_routing"]["picked_model"] == "pick-for-b"


# ── Explicit model availability & local pi models.json checks ───────────────


@pytest.mark.asyncio
async def test_verified_catalog_rejects_unavailable_explicit_model_before_launch() -> None:
    created: list[dict[str, Any]] = []
    verified_listing = ModelListing(
        source="live",
        verified=True,
        models=(
            ModelEntry(id="gpt-6.1-sol", family="openai"),
            ModelEntry(id="gpt-6-astra", family="openai"),
        ),
        note="live catalog",
    )
    with patch(
        "omnigent.models.model_catalog.list_models_for_worker",
        return_value=verified_listing,
    ):
        async with _server(created, {"queued": True}) as client:
            raw = await _dispatch_raw(client, model="gpt-99-nonexistent")

    assert created == []  # failed clearly before creating any child session
    assert "not available" in raw
    assert "gpt-99-nonexistent" in raw
    assert "gpt-6.1-sol" in raw


@pytest.mark.asyncio
async def test_verified_catalog_accepts_matching_explicit_model() -> None:
    created: list[dict[str, Any]] = []
    verified_listing = ModelListing(
        source="live",
        verified=True,
        models=(ModelEntry(id="databricks-gpt-6-astra", family="openai"),),
        note="live catalog",
    )
    with patch(
        "omnigent.models.model_catalog.list_models_for_worker",
        return_value=verified_listing,
    ):
        async with _server(created, {"queued": True}) as client:
            handle = await _dispatch(client, model="gpt-6-astra")

    assert handle["status"] == "launching"
    assert created[0]["model_override"] == "gpt-6-astra"
    assert created[0]["labels"][EXPLICIT_MODEL_LABEL_KEY] == "1"


@pytest.mark.asyncio
async def test_verified_empty_catalog_rejects_explicit_model_with_note() -> None:
    created: list[dict[str, Any]] = []
    empty_listing = ModelListing(
        source="live",
        verified=True,
        models=(),
        note="allowlist excluded all endpoints",
    )
    with patch("omnigent.models.model_catalog.list_models_for_worker", return_value=empty_listing):
        async with _server(created, {"queued": True}) as client:
            raw = await _dispatch_raw(client, model="gpt-6-astra")

    assert created == []
    assert "not available" in raw
    assert "allowlist excluded all endpoints" in raw


@pytest.mark.asyncio
async def test_unverified_catalog_does_not_false_reject_valid_explicit_model() -> None:
    created: list[dict[str, Any]] = []
    unverified_listing = ModelListing(
        source="static",
        verified=False,
        models=(),
        note="subscription CLI exposes no pre-launch listing",
    )
    with patch(
        "omnigent.models.model_catalog.list_models_for_worker",
        return_value=unverified_listing,
    ):
        async with _server(created, {"queued": True}) as client:
            handle = await _dispatch(client, model="gpt-6-astra")

    assert handle["status"] == "launching"
    assert created[0]["model_override"] == "gpt-6-astra"


@pytest.mark.asyncio
async def test_pi_local_models_json_allows_configured_local_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "models.json").write_text(
        json.dumps(
            {
                "providers": {
                    "pollux": {
                        "models": [
                            {"id": "qwen38-flash-next"},
                            {"id": "qwen38-flash-next:low"},
                        ]
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path))

    # Even if cloud listing is verified and lacks local models, pollux/* passes.
    cloud_only = ModelListing(
        source="live",
        verified=True,
        models=(ModelEntry(id="claude-sonnet-5", family="claude"),),
        note="cloud catalog",
    )
    created: list[dict[str, Any]] = []
    with patch("omnigent.models.model_catalog.list_models_for_worker", return_value=cloud_only):
        async with _server(created, {"queued": True}, child_title="pi:worker") as client:
            handle = await _dispatch(
                client, agent="pi", harness="pi", model="pollux/qwen38-flash-next"
            )

    assert handle["status"] == "launching"
    assert created[0]["model_override"] == "pollux/qwen38-flash-next"
    assert created[0]["labels"][EXPLICIT_MODEL_LABEL_KEY] == "1"


@pytest.mark.asyncio
async def test_pi_local_models_json_rejects_typo_before_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "models.json").write_text(
        json.dumps(
            {
                "providers": {
                    "pollux": {
                        "models": [
                            {"id": "qwen38-flash-next"},
                            {"id": "qwen38-27b"},
                        ]
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path))

    created: list[dict[str, Any]] = []
    async with _server(created, {"queued": True}, child_title="pi:worker") as client:
        raw = await _dispatch_raw(
            client, agent="pi", harness="pi", model="pollux/qwen38-flash-nex"
        )

    assert created == []
    assert "not configured under pi provider 'pollux'" in raw
    assert "qwen38-flash-next" in raw


@pytest.mark.asyncio
async def test_pi_local_models_json_falls_through_for_unconfigured_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "models.json").write_text(
        json.dumps({"providers": {"pollux": {"models": [{"id": "qwen38-flash-next"}]}}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path))

    unverified = ModelListing(source="none", verified=False, models=(), note="unverified")
    created: list[dict[str, Any]] = []
    with patch("omnigent.models.model_catalog.list_models_for_worker", return_value=unverified):
        async with _server(created, {"queued": True}, child_title="pi:worker") as client:
            handle = await _dispatch(
                client, agent="pi", harness="pi", model="castor/muse-glimmer-30b-dflash"
            )

    assert handle["status"] == "launching"
    assert created[0]["model_override"] == "castor/muse-glimmer-30b-dflash"


def test_session_create_body_tags_explicit_model() -> None:
    with_model = tool_dispatch._build_session_create_body(
        "agent_1", PARENT_ID, "child", model="gpt-6-astra"
    )
    without_model = tool_dispatch._build_session_create_body("agent_1", PARENT_ID, "child")

    assert with_model["model_override"] == "gpt-6-astra"
    assert with_model["labels"][EXPLICIT_MODEL_LABEL_KEY] == "1"
    assert "labels" not in without_model


@pytest.mark.asyncio
async def test_pi_local_models_json_rejects_empty_declared_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A provider declared in models.json with ``models: []`` fails clearly."""
    (tmp_path / "models.json").write_text(
        json.dumps({"providers": {"local-empty": {"models": []}}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path))

    created: list[dict[str, Any]] = []
    async with _server(created, {"queued": True}, child_title="pi:worker") as client:
        raw = await _dispatch_raw(client, agent="pi", harness="pi", model="local-empty/any-model")

    assert created == []
    assert "not configured under pi provider 'local-empty'" in raw
    assert "declares no models" in raw


@pytest.mark.asyncio
async def test_sys_session_create_agent_id_rejects_unavailable_verified_model() -> None:
    """``sys_session_create(agent_id=..., model=...)`` fails before POST on verified miss."""
    from omnigent.runner.tool_dispatch import execute_tool

    posts: list[dict[str, Any]] = []

    async def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v1/agents/ag_claude":
            return httpx.Response(
                200,
                json={"id": "ag_claude", "name": "claude_code", "harness": "claude-native"},
            )
        if request.method == "POST" and request.url.path == "/v1/sessions":
            posts.append(json.loads(request.content))
            return httpx.Response(201, json={"id": "conv_child", "agent_id": "ag_claude"})
        return httpx.Response(404)

    verified = ModelListing(
        source="databricks",
        verified=True,
        models=(ModelEntry(id="databricks-claude-sonnet-4-6", family="claude"),),
        note=None,
    )
    with patch("omnigent.models.model_catalog.list_models_for_worker", return_value=verified):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(_handler), base_url="http://server"
        ) as client:
            raw = await execute_tool(
                tool_name="sys_session_create",
                arguments=json.dumps(
                    {"agent_id": "ag_claude", "model": "databricks-claude-nonexistent"}
                ),
                server_client=client,
                conversation_id=PARENT_ID,
            )

    assert posts == []
    parsed = json.loads(raw)
    assert "not available" in parsed["error"]
    assert "databricks-claude-nonexistent" in parsed["error"]


@pytest.mark.asyncio
async def test_sys_session_create_agent_id_rejects_pi_local_typo_before_post(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from omnigent.runner.tool_dispatch import execute_tool

    (tmp_path / "models.json").write_text(
        json.dumps({"providers": {"local-vllm": {"models": [{"id": "qwen38-flash-next"}]}}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path))

    posts: list[dict[str, Any]] = []

    async def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v1/agents/ag_pi":
            return httpx.Response(200, json={"id": "ag_pi", "name": "pi_worker", "harness": "pi"})
        if request.method == "POST" and request.url.path == "/v1/sessions":
            posts.append(json.loads(request.content))
            return httpx.Response(201, json={"id": "conv_child", "agent_id": "ag_pi"})
        return httpx.Response(404)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_handler), base_url="http://server"
    ) as client:
        raw = await execute_tool(
            tool_name="sys_session_create",
            arguments=json.dumps({"agent_id": "ag_pi", "model": "local-vllm/qwen-typo"}),
            server_client=client,
            conversation_id=PARENT_ID,
        )

    assert posts == []
    parsed = json.loads(raw)
    assert "not configured under pi provider 'local-vllm'" in parsed["error"]


@pytest.mark.asyncio
async def test_sys_session_create_config_path_rejects_pi_typo_and_verified_miss_before_post(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from omnigent.runner.tool_dispatch import execute_tool

    (tmp_path / "models.json").write_text(
        json.dumps({"providers": {"local-vllm": {"models": [{"id": "qwen38-flash-next"}]}}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path))
    (tmp_path / "pi_worker.yaml").write_text(
        "name: pi_worker\nprompt: help\nexecutor:\n  harness: pi\n",
        encoding="utf-8",
    )
    (tmp_path / "claude_worker.yaml").write_text(
        "name: claude_worker\nprompt: help\nexecutor:\n  harness: claude-native\n",
        encoding="utf-8",
    )

    posts: list[httpx.Request] = []

    async def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v1/info":
            return httpx.Response(200, json={"session_bundle_model_override": True})
        if request.method == "POST" and request.url.path == "/v1/sessions":
            posts.append(request)
            return httpx.Response(201, json={"session_id": "conv_child", "agent_id": "ag_new"})
        return httpx.Response(404)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_handler), base_url="http://server"
    ) as client:
        pi_raw = await execute_tool(
            tool_name="sys_session_create",
            arguments=json.dumps({"config_path": "pi_worker.yaml", "model": "local-vllm/typo"}),
            server_client=client,
            conversation_id=PARENT_ID,
            runner_workspace=tmp_path,
        )
        verified = ModelListing(
            source="databricks",
            verified=True,
            models=(ModelEntry(id="databricks-claude-sonnet-4-6", family="claude"),),
            note=None,
        )
        with patch("omnigent.models.model_catalog.list_models_for_worker", return_value=verified):
            claude_raw = await execute_tool(
                tool_name="sys_session_create",
                arguments=json.dumps(
                    {
                        "config_path": "claude_worker.yaml",
                        "model": "databricks-claude-nonexistent",
                    }
                ),
                server_client=client,
                conversation_id=PARENT_ID,
                runner_workspace=tmp_path,
            )

    assert posts == []
    assert "not configured under pi provider 'local-vllm'" in json.loads(pi_raw)["error"]
    assert "not available" in json.loads(claude_raw)["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "expected_fragment"),
    [
        ("claude-opus-4-8", "applies only when a sub-agent session is first created"),
        ("--evil-flag", "invalid 'model'"),
    ],
    ids=["valid-model-on-continuation", "invalid-model-on-continuation"],
)
async def test_continuation_with_explicit_model_fails_clearly(
    model: str, expected_fragment: str
) -> None:
    """Continuing an existing named child with explicit ``args.model`` never posts."""
    posts: list[dict[str, Any]] = []

    async def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == f"/v1/sessions/{PARENT_ID}":
            return httpx.Response(200, json={"id": PARENT_ID, "agent_id": "agent_1"})
        if request.method == "GET" and "child_sessions" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": CHILD_ID,
                            "title": "claude_code:worker",
                            "parent_session_id": PARENT_ID,
                            "labels": {},
                            "busy": False,
                        }
                    ],
                    "has_more": False,
                },
            )
        if request.method == "POST":
            posts.append(json.loads(request.content))
            return httpx.Response(202, json={"queued": True})
        return httpx.Response(404)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_handler), base_url="http://server"
    ) as client:
        raw = await _dispatch_raw(
            client, agent="claude_code", harness="claude-sdk", title="worker", model=model
        )

    assert posts == []
    assert expected_fragment in raw


@pytest.mark.parametrize(
    "payload",
    [
        {"model_routing": {"picked_model": "glm-5-2", "applied": "false", "model": "gpt-5-5"}},
        {"model_routing": {"picked_model": "glm-5-2", "model": "glm-5-2"}},
        {"model_routing": {"picked_model": "glm-5-2", "applied": None, "model": "glm-5-2"}},
    ],
)
def test_routed_model_report_requires_strict_bool_applied(payload: dict[str, Any]) -> None:
    """Non-boolean or missing ``applied`` is rejected instead of collapsing to ``routed=True``."""
    resp = httpx.Response(202, json=payload)
    assert tool_dispatch._routed_model_report(resp, None) is None


@pytest.mark.asyncio
async def test_sys_session_create_checks_real_list_models_for_worker_via_provider_http(
    tmp_path: Path,
) -> None:
    """Exercise ``sys_session_create`` through real ``list_models_for_worker`` + HTTP mock."""
    from omnigent.models import model_catalog
    from omnigent.runner.tool_dispatch import execute_tool

    (tmp_path / "claude_worker.yaml").write_text(
        "name: claude_worker\nprompt: help\nexecutor:\n  harness: claude-native\n",
        encoding="utf-8",
    )
    posts: list[httpx.Request] = []

    async def _server_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v1/info":
            return httpx.Response(200, json={"session_bundle_model_override": True})
        if request.method == "POST" and request.url.path == "/v1/sessions":
            posts.append(request)
            return httpx.Response(201, json={"session_id": "conv_child", "agent_id": "ag_new"})
        return httpx.Response(404)

    provider = model_catalog.ResolvedModelProvider(
        kind="key",
        family="anthropic",
        base_url="https://api.anthropic.test",
        api_key="test-key",
    )
    provider_transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            json={"data": [{"id": "claude-sonnet-4-6"}]},
            request=req,
        )
    )
    real_httpx_client = httpx.Client

    def _patched_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = provider_transport
        return real_httpx_client(*args, **kwargs)

    model_catalog.clear_model_catalog_cache()
    try:
        with (
            patch.object(model_catalog, "resolve_model_provider", return_value=provider),
            patch.object(model_catalog.httpx, "Client", side_effect=_patched_client),
        ):
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(_server_handler), base_url="http://server"
            ) as client:
                rejected_raw = await execute_tool(
                    tool_name="sys_session_create",
                    arguments=json.dumps(
                        {
                            "config_path": "claude_worker.yaml",
                            "model": "claude-nonexistent-9",
                        }
                    ),
                    server_client=client,
                    conversation_id=PARENT_ID,
                    runner_workspace=tmp_path,
                )
    finally:
        model_catalog.clear_model_catalog_cache()

    assert posts == []
    assert "not available" in json.loads(rejected_raw)["error"]
    assert "claude-sonnet-4-6" in json.loads(rejected_raw)["error"]


@pytest.mark.asyncio
async def test_runner_session_models_route_includes_pi_local_providers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runner ``GET /v1/sessions/{id}/models`` publishes runner-local ``pi_local_providers``."""
    from fastapi import FastAPI

    from omnigent.runner.model_option_routes import register_model_option_routes

    (tmp_path / "models.json").write_text(
        json.dumps(
            {
                "providers": {
                    "runner-vllm": {"models": [{"id": "qwen38-flash-next"}]},
                    "runner-empty": {"models": []},
                    "creds-only": {"baseUrl": "http://localhost:8080"},
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path))

    app = FastAPI()

    async def _no_spec(_sid: str) -> Any:
        return None

    async def _noop(*_args: Any, **_kwargs: Any) -> Any:
        return []

    register_model_option_routes(
        app,
        _claude_model_options_rows={},
        _codex_native_model_options=_noop,
        _opencode_native_model_options=_noop,
        _resolve_session_agent_spec=_no_spec,
        _resolve_session_claude_launch_config=_no_spec,
        _resolve_session_skills=_noop,
        _session_cursor_model_names={},
        _session_harness_name=lambda _sid: None,
        _session_spec_cache={},
        server_client=httpx.AsyncClient(base_url="http://server"),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://runner"
    ) as client:
        resp = await client.get("/v1/sessions/conv_1/models")

    assert resp.status_code == 200
    assert resp.json() == {
        "workers": {},
        "pi_local_providers": {
            "runner-vllm": ["qwen38-flash-next"],
            "runner-empty": [],
        },
    }
