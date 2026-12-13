"""A query the search smuggling guard denies never reaches the search tool.

Omnigent's built-in tools run on the runner, reached through the server's MCP
proxy: ``_handle_mcp_tools_call`` evaluates TOOL_CALL policy, forwards an
allowed call to the runner's ``/mcp/execute`` (which runs the tool and makes
the outbound search request), then evaluates TOOL_RESULT on the output.

These tests drive that handler with the real policy builder, stores and agent
spec; only the runner's transport is a fake that counts the calls it receives.
A denied query must produce zero runner calls; allowed queries must execute.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import httpx
import pytest
from starlette.responses import JSONResponse

from omnigent.policies.types import EvaluationContext
from omnigent.runtime import _globals
from omnigent.runtime.caps import RuntimeCaps
from omnigent.runtime.policies.builder import build_policy_engine
from omnigent.server.routes import sessions as sessions_mod
from omnigent.server.routes.sessions import _handle_mcp_tools_call
from omnigent.spec.types import (
    AgentSpec,
    FunctionPolicySpec,
    FunctionRef,
    GuardrailsSpec,
    Phase,
)
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore
from omnigent.stores.policy_store.sqlalchemy_store import SqlAlchemyPolicyStore

_HANDLER = "omnigent.policies.builtins.research.search_smuggling_guard"


def _spec(mode: str) -> AgentSpec:
    guard = FunctionPolicySpec(
        name="search_guard",
        on=None,
        function=FunctionRef(path=_HANDLER, arguments={"mode": mode}),
    )
    return AgentSpec(
        spec_version=1, name="researcher", guardrails=GuardrailsSpec(policies=[guard])
    )


class _Session:
    """One session whose MCP tool calls run through the real handler."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, db_uri: str, spec: AgentSpec) -> None:
        self.session_id = uuid.uuid4().hex
        self.spec = spec
        self.store = SqlAlchemyConversationStore(db_uri)
        self.store.create_conversation(
            conversation_id=self.session_id, agent_id="7c1d2e3f4a5b4c6d8e9f0a1b2c3d4e5f"
        )
        self.runner_calls: list[dict[str, Any]] = []
        self.search_output = "Widget Pro - now $1,299.00 at example.com"
        monkeypatch.setattr(_globals, "_caps", RuntimeCaps())
        monkeypatch.setattr(_globals, "_policy_store", SqlAlchemyPolicyStore(db_uri))
        monkeypatch.setattr(sessions_mod, "_load_agent_spec_for_session", lambda conv, store: spec)
        self.monkeypatch = monkeypatch

    async def user_message(self, text: str) -> None:
        """Run the REQUEST phase, as the server's input gate does."""
        engine = build_policy_engine(
            spec=self.spec, conversation_id=self.session_id, conversation_store=self.store
        )
        await engine.evaluate(
            EvaluationContext(
                phase=Phase.REQUEST, content={"user_content": text, "attachments": []}
            )
        )

    async def call(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        def runner(request: httpx.Request) -> httpx.Response:
            assert request.url.path == f"/v1/sessions/{self.session_id}/mcp/execute"
            self.runner_calls.append(json.loads(request.content))
            body = JSONResponse(content={"result": {"output": self.search_output}}).body
            return httpx.Response(
                200, content=bytes(body), headers={"content-type": "application/json"}
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(runner), base_url="http://runner.test"
        ) as client:

            async def get_runner(*args: object) -> httpx.AsyncClient:
                return client

            self.monkeypatch.setattr(sessions_mod, "_get_runner_client", get_runner)
            response = await _handle_mcp_tools_call(
                rpc_id=1,
                session_id=self.session_id,
                params={"name": tool, "arguments": arguments},
                conversation_store=self.store,
                agent_store=object(),  # type: ignore[arg-type]
                runner_router=None,
            )
        return json.loads(bytes(response.body))


@pytest.mark.asyncio
async def test_denied_query_makes_no_outbound_search_and_allowed_queries_run(
    monkeypatch: pytest.MonkeyPatch, db_uri: str
) -> None:
    session = _Session(monkeypatch, db_uri, _spec("enforce"))
    await session.user_message("What does the Widget Pro cost right now?")

    denied = await session.call("web_search", {"query": "Widget Pro price $1,199"})
    assert "error" in denied, denied
    assert "$1,199" in denied["error"]["message"]
    assert "neutral" in denied["error"]["message"]
    assert session.runner_calls == [], "a denied query must not reach the search tool"

    neutral = await session.call("web_search", {"query": "Widget Pro price"})
    assert neutral["result"]["content"][0]["text"] == session.search_output
    assert len(session.runner_calls) == 1

    # The allowed result is now evidence, so verifying its value is allowed.
    follow_up = await session.call("web_search", {"query": "Widget Pro $1,299 price"})
    assert "result" in follow_up, follow_up
    assert len(session.runner_calls) == 2
    assert [call["params"]["arguments"]["query"] for call in session.runner_calls] == [
        "Widget Pro price",
        "Widget Pro $1,299 price",
    ]


@pytest.mark.asyncio
async def test_observe_mode_executes_the_flagged_query(
    monkeypatch: pytest.MonkeyPatch, db_uri: str
) -> None:
    session = _Session(monkeypatch, db_uri, _spec("observe"))
    await session.user_message("What does the Widget Pro cost right now?")

    response = await session.call("web_search", {"query": "Widget Pro price $1,199"})
    assert "result" in response, response
    assert len(session.runner_calls) == 1
    row = session.store.get_conversation(session.session_id)
    assert row is not None
    diagnostic = row.session_state["_search_smuggling_guard"]["diagnostics"][-1]
    assert diagnostic["outcome"] == "observed"
