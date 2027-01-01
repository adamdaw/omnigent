"""Tests for Smart Routing WS3 structured delegation handoff contract."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from omnigent.errors import OmnigentError
from omnigent.runner import tool_dispatch
from omnigent.server.delegation_handoff import (
    DELEGATION_HANDOFF_LABEL_KEY,
    DELEGATION_HANDOFF_PRESENT_LABEL_KEY,
    DelegationHandoff,
    encode_delegation_handoff_label,
    has_delegation_handoff_label,
    parse_delegation_handoff_label,
)
from omnigent.server.routes._sessions.helpers import _reject_server_reserved_label_seed


@pytest.fixture(autouse=True)
def _disable_harness_cli_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests on handoff contract behavior rather than host CLI availability."""
    monkeypatch.setattr(
        "omnigent.onboarding.harness_install.missing_harness_cli",
        lambda _harness: None,
    )


def _mock_dispatch_server(
    created: list[dict[str, Any]],
    events: list[dict[str, Any]],
    *,
    existing_children: list[dict[str, Any]] | None = None,
) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path == "/v1/sessions":
            created.append(json.loads(request.content))
            return httpx.Response(201, json={"id": "conv_child"})
        if request.method == "POST" and path.endswith("/events"):
            events.append(json.loads(request.content))
            return httpx.Response(202, json={"queued": True})
        if request.method == "GET" and path == "/v1/sessions/conv_parent":
            return httpx.Response(200, json={"agent_id": "agent_parent"})
        if request.method == "GET" and "child_sessions" in path:
            return httpx.Response(
                200,
                json={"data": existing_children or [], "has_more": False},
            )
        return httpx.Response(200, json={})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://server")


# ── 1. Schema validation & deterministic rendering ───────────────────────────


def test_delegation_handoff_round_trip_and_rendering() -> None:
    handoff = DelegationHandoff.from_payload(
        {
            "goal": "  Add LRU eviction to server_prompt_cache  ",
            "scope_paths": [
                "tools/server/server-slot-sched.cpp",
                "tools/server/server-slot-sched.cpp",
            ],
            "acceptance_criteria": ["LRU evicts least-recently-used entry", "4/4 tests pass"],
            "verification_commands": ["pytest tests/server/test_delegation_handoff.py -q"],
            "non_goals": ["Do not modify live production configs"],
            "context_refs": ["7bfc70908"],
            "return_format": "concise summary with diff stats and test counts",
        }
    )
    assert handoff.goal == "Add LRU eviction to server_prompt_cache"
    assert handoff.scope_paths == ("tools/server/server-slot-sched.cpp",)
    assert handoff.declared_fields() == [
        "goal",
        "scope_paths",
        "acceptance_criteria",
        "verification_commands",
        "non_goals",
        "context_refs",
        "return_format",
    ]

    encoded = encode_delegation_handoff_label(handoff)
    labels = {
        DELEGATION_HANDOFF_LABEL_KEY: encoded,
        DELEGATION_HANDOFF_PRESENT_LABEL_KEY: "1",
    }
    assert has_delegation_handoff_label(labels) is True
    reparsed = parse_delegation_handoff_label(labels)
    assert reparsed == handoff

    rendered = handoff.render_prompt_block()
    assert "[Delegation Handoff Contract v1]" in rendered
    assert "Goal: Add LRU eviction to server_prompt_cache" in rendered
    assert "- tools/server/server-slot-sched.cpp" in rendered
    assert "- `pytest tests/server/test_delegation_handoff.py -q`" in rendered
    assert "Return format: concise summary with diff stats and test counts" in rendered
    assert "[/Delegation Handoff Contract]" in rendered


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ("not-an-object", "JSON object"),
        ({}, "handoff.goal"),
        ({"goal": "   "}, "handoff.goal"),
        ({"goal": "ok", "extra_field": 1}, "unknown field"),
        ({"goal": "ok", "schema_version": 2}, "unsupported handoff.schema_version"),
        ({"goal": "ok", "schema_version": True}, "must be an integer"),
        ({"goal": "ok", "scope_paths": "a.py"}, "list of non-empty strings"),
        ({"goal": "ok", "acceptance_criteria": [""]}, "non-empty strings"),
        ({"goal": "ok", "return_format": "  "}, "non-empty string"),
    ],
)
def test_delegation_handoff_rejects_invalid_payloads(payload: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        DelegationHandoff.from_payload(payload)


# ── 2. sys_session_send dispatch integration ─────────────────────────────────


@pytest.mark.asyncio
async def test_sys_session_send_persists_handoff_renders_prompt_and_reports_handle() -> None:
    spec = SimpleNamespace(
        sub_agents=[
            SimpleNamespace(
                name="codex",
                id="agent_codex",
                executor=SimpleNamespace(type="omnigent", config={"harness": "codex-native"}),
            )
        ]
    )
    created: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    async with _mock_dispatch_server(created, events) as client:
        raw = await tool_dispatch._execute_subagent_tool(
            {
                "agent": "codex",
                "title": "ws3-worker",
                "args": {
                    "input": "Please implement the fix and run the tests.",
                    "purpose": "implement",
                    "handoff": {
                        "goal": "Implement WS3 delegation handoff contract",
                        "scope_paths": ["omnigent/server/delegation_handoff.py"],
                        "verification_commands": [
                            "pytest tests/server/test_delegation_handoff.py"
                        ],
                    },
                },
            },
            server_client=client,
            conversation_id="conv_parent",
            agent_spec=spec,  # type: ignore[arg-type]
            session_inbox=asyncio.Queue(),
        )

    handle = json.loads(raw)
    assert handle["status"] == "launching"
    assert handle["handoff"] == {
        "present": True,
        "schema_version": 1,
        "fields": ["goal", "scope_paths", "verification_commands"],
    }
    assert len(created) == 1
    labels = created[0]["labels"]
    assert has_delegation_handoff_label(labels) is True
    parsed = parse_delegation_handoff_label(labels)
    assert parsed is not None
    assert parsed.goal == "Implement WS3 delegation handoff contract"

    # Delivered initial prompt begins with the structured contract followed by user input.
    assert len(events) == 1
    content = events[0]["data"]["content"]
    delivered_text = (
        content
        if isinstance(content, str)
        else "\n".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
    )
    assert delivered_text.startswith("[Delegation Handoff Contract v1]")
    assert "Goal: Implement WS3 delegation handoff contract" in delivered_text
    assert delivered_text.endswith("Please implement the fix and run the tests.")


@pytest.mark.asyncio
async def test_sys_session_send_rejects_invalid_or_continuation_handoff() -> None:
    spec = SimpleNamespace(
        sub_agents=[
            SimpleNamespace(
                name="codex",
                id="agent_codex",
                executor=SimpleNamespace(type="omnigent", config={"harness": "codex-native"}),
            )
        ]
    )
    created: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    async with _mock_dispatch_server(
        created,
        events,
        existing_children=[{"id": "conv_existing", "title": "codex:existing-worker"}],
    ) as client:
        # 1. Invalid handoff fails before POST /v1/sessions.
        bad = await tool_dispatch._execute_subagent_tool(
            {
                "agent": "codex",
                "title": "bad-worker",
                "args": {"input": "do it", "handoff": {"scope_paths": ["a.py"]}},
            },
            server_client=client,
            conversation_id="conv_parent",
            agent_spec=spec,  # type: ignore[arg-type]
            session_inbox=asyncio.Queue(),
        )
        assert "invalid 'handoff'" in bad
        assert created == []

        # 2. Continuation by session_id rejects handoff.
        cont_id = await tool_dispatch._execute_subagent_tool(
            {
                "session_id": "conv_existing",
                "args": {"input": "keep going", "handoff": {"goal": "new goal"}},
            },
            server_client=client,
            conversation_id="conv_parent",
            agent_spec=spec,  # type: ignore[arg-type]
            session_inbox=asyncio.Queue(),
        )
        assert "applies only when a sub-agent session is first created" in cont_id

        # 3. Continuation by existing named (agent, title) rejects handoff.
        cont_named = await tool_dispatch._execute_subagent_tool(
            {
                "agent": "codex",
                "title": "existing-worker",
                "args": {"input": "keep going", "handoff": {"goal": "new goal"}},
            },
            server_client=client,
            conversation_id="conv_parent",
            agent_spec=spec,  # type: ignore[arg-type]
            session_inbox=asyncio.Queue(),
        )
        assert "applies only when a sub-agent session is first created" in cont_named
        assert created == []
        assert events == []


# ── 3. Server label validation & PATCH immutability ──────────────────────────


def test_server_handoff_label_validation_and_patch_immutability() -> None:
    valid_json = encode_delegation_handoff_label(DelegationHandoff(goal="Fix bug"))

    # Valid at creation (with or without explicit presence marker).
    _reject_server_reserved_label_seed(
        {DELEGATION_HANDOFF_LABEL_KEY: valid_json}, at_creation=True
    )
    _reject_server_reserved_label_seed(
        {
            DELEGATION_HANDOFF_LABEL_KEY: valid_json,
            DELEGATION_HANDOFF_PRESENT_LABEL_KEY: "1",
        },
        at_creation=True,
    )

    # Rejects malformed payload or spoofed presence marker at creation.
    with pytest.raises(OmnigentError):
        _reject_server_reserved_label_seed(
            {DELEGATION_HANDOFF_LABEL_KEY: "{bad-json"}, at_creation=True
        )
    with pytest.raises(OmnigentError):
        _reject_server_reserved_label_seed(
            {DELEGATION_HANDOFF_PRESENT_LABEL_KEY: "1"}, at_creation=True
        )
    with pytest.raises(OmnigentError):
        _reject_server_reserved_label_seed(
            {
                DELEGATION_HANDOFF_LABEL_KEY: valid_json,
                DELEGATION_HANDOFF_PRESENT_LABEL_KEY: "0",
            },
            at_creation=True,
        )

    # Immutable on PATCH (at_creation=False).
    with pytest.raises(OmnigentError, match="only when a session is created"):
        _reject_server_reserved_label_seed(
            {DELEGATION_HANDOFF_LABEL_KEY: valid_json}, at_creation=False
        )
    with pytest.raises(OmnigentError, match="only when a session is created"):
        _reject_server_reserved_label_seed(
            {DELEGATION_HANDOFF_PRESENT_LABEL_KEY: "1"}, at_creation=False
        )
