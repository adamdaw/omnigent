"""Tests for replaying ``Session.pending_elicitations`` on REPL attach/resume."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from omnigent_client import OmnigentClient
from omnigent_client._sessions import Session
from omnigent_ui_sdk.terminal._host import TerminalHost

from omnigent.repl import _repl as repl_mod
from omnigent.server.schemas import ElicitationRequestEvent, ElicitationResolvedEvent


def _make_pending_dict(
    elicitation_id: str = "elicit_1",
    *,
    message: str = "Approve running tool?",
    policy_name: str = "approve_shell",
    phase: str = "tool_call",
    content_preview: str = "ls -la",
    target_session_id: str | None = None,
) -> dict[str, object]:
    params: dict[str, object] = {
        "mode": "form",
        "message": message,
        "policy_name": policy_name,
        "phase": phase,
        "content_preview": content_preview,
    }
    if target_session_id is not None:
        params["target_session_id"] = target_session_id
    return {
        "type": "response.elicitation_request",
        "elicitation_id": elicitation_id,
        "method": "elicitation/create",
        "params": params,
    }


def _make_snapshot(
    session_id: str = "conv_parent",
    pending: list[dict[str, object]] | None = None,
) -> Session:
    return Session(
        id=session_id,
        agent_id="ag_1",
        status="running",
        created_at=1_700_000_000,
        pending_elicitations=list(pending or []),
    )


async def test_attach_replays_pending_elicitations_after_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cold attach renders history first, then replays pending approvals at the bottom."""
    order: list[str] = []
    replayed_events: list[ElicitationRequestEvent] = []

    snapshot = _make_snapshot(
        "conv_parent",
        pending=[
            _make_pending_dict("elicit_own", message="Approve parent action?"),
            _make_pending_dict(
                "elicit_child",
                message="Approve child action?",
                target_session_id="conv_child_42",
            ),
        ],
    )

    client = Mock(spec=OmnigentClient)
    client.sessions = SimpleNamespace(get=AsyncMock(return_value=snapshot))

    session = repl_mod._SessionsChatReplAdapter(
        client=client,
        agent_name="polly",
        session_id="conv_parent",
        attach_only=True,
    )
    monkeypatch.setattr(session, "_ensure_session", AsyncMock(return_value="conv_parent"))
    monkeypatch.setattr(
        repl_mod,
        "_list_all_conversation_items",
        AsyncMock(
            return_value=[
                {
                    "id": "item_1",
                    "type": "message",
                    "response_id": "resp_1",
                    "data": {"role": "user", "content": [{"type": "input_text", "text": "hi"}]},
                }
            ]
        ),
    )

    def _fake_render_history(*args: object, **kwargs: object) -> None:
        order.append("history")

    monkeypatch.setattr(repl_mod, "_render_history_item", _fake_render_history)

    def _on_snapshot_elicitation(ev: object) -> None:
        assert isinstance(ev, ElicitationRequestEvent)
        order.append(f"elicit:{ev.elicitation_id}")
        replayed_events.append(ev)

    session._on_snapshot_elicitation = _on_snapshot_elicitation  # type: ignore[attr-defined]

    host = Mock(spec=TerminalHost)
    fmt = Mock(accent="blue", muted="dim")

    await repl_mod._attach_to_conversation(
        "conv_parent",
        session,
        client,
        host,
        fmt,
        ui_name="Polly",
        redraw_screen=False,
    )

    assert order == ["history", "elicit:elicit_own", "elicit:elicit_child"]
    assert replayed_events[0].params.target_session_id is None
    assert replayed_events[1].params.target_session_id == "conv_child_42"


async def test_attach_replays_pending_elicitations_on_empty_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Turn-1 pending approvals still replay when no items are committed yet."""
    replayed_ids: list[str] = []
    snapshot = _make_snapshot(
        "conv_fresh",
        pending=[_make_pending_dict("elicit_turn1")],
    )

    client = Mock(spec=OmnigentClient)
    client.sessions = SimpleNamespace(get=AsyncMock(return_value=snapshot))

    session = repl_mod._SessionsChatReplAdapter(
        client=client,
        agent_name="polly",
        session_id="conv_fresh",
        attach_only=True,
    )
    monkeypatch.setattr(session, "_ensure_session", AsyncMock(return_value="conv_fresh"))
    monkeypatch.setattr(
        repl_mod,
        "_list_all_conversation_items",
        AsyncMock(return_value=[]),
    )
    session._on_snapshot_elicitation = lambda ev: replayed_ids.append(  # type: ignore[attr-defined]
        getattr(ev, "elicitation_id", "")
    )

    host = Mock(spec=TerminalHost)
    fmt = Mock(accent="blue", muted="dim")

    await repl_mod._attach_to_conversation(
        "conv_fresh",
        session,
        client,
        host,
        fmt,
        ui_name="Polly",
        redraw_screen=False,
    )

    assert replayed_ids == ["elicit_turn1"]


def test_replay_pending_elicitations_skips_malformed_and_duplicates() -> None:
    """Malformed entries and duplicate elicitation ids are filtered safely."""
    dispatched: list[str] = []
    session = SimpleNamespace(
        _on_event=lambda ev: dispatched.append(getattr(ev, "elicitation_id", ""))
    )
    snapshot = SimpleNamespace(
        pending_elicitations=[
            {"type": "response.elicitation_request", "params": {"message": "missing id"}},
            "junk",
            _make_pending_dict("elicit_a"),
            _make_pending_dict("elicit_a"),
            _make_pending_dict("elicit_b"),
        ]
    )

    count = repl_mod._replay_pending_elicitations(session, snapshot)  # type: ignore[arg-type]

    assert count == 2
    assert dispatched == ["elicit_a", "elicit_b"]


async def test_run_repl_cold_attach_serializes_and_deduplicates_replayed_elicitations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end ``run_repl`` attach replays, serializes, deduplicates, and resolves."""
    snapshot = _make_snapshot(
        "conv_parent",
        pending=[
            _make_pending_dict(
                "elicit_1",
                message="First approval",
                target_session_id="conv_child_1",
            ),
            _make_pending_dict(
                "elicit_2",
                message="Second approval",
            ),
            _make_pending_dict(
                "elicit_already_done",
                message="Resolved while loading",
            ),
        ],
    )

    resolve_calls: list[tuple[str, str, dict[str, object]]] = []

    async def _fake_resolve(
        session_id: str,
        elicitation_id: str,
        payload: dict[str, object],
    ) -> dict[str, object]:
        resolve_calls.append((session_id, elicitation_id, payload))
        return {}

    stream_gate = asyncio.Event()

    async def _fake_stream(_session_id: str):
        # Emit an already-resolved event for elicit_already_done before snapshot replay,
        # then stay open until the test finishes.
        yield ElicitationResolvedEvent(
            type="response.elicitation_resolved",
            elicitation_id="elicit_already_done",
            action="accept",
        )
        await stream_gate.wait()

    client = Mock(spec=OmnigentClient)
    client.sessions = SimpleNamespace(
        get=AsyncMock(return_value=snapshot),
        stream=_fake_stream,
        resolve_elicitation=_fake_resolve,
        list_child_sessions=AsyncMock(return_value=[]),
        list_items=AsyncMock(return_value=[]),
    )

    prompted_messages: list[str] = []
    prompt_ready_1 = asyncio.Event()
    prompt_ready_2 = asyncio.Event()

    class _FakeHost:
        def __init__(self) -> None:
            self.outputs: list[object] = []

        def output(self, item: object) -> None:
            self.outputs.append(item)
            text = str(item)
            if "First approval" in text:
                prompted_messages.append("First approval")
                prompt_ready_1.set()
            elif "Second approval" in text:
                prompted_messages.append("Second approval")
                prompt_ready_2.set()

        def update_context_usage(self, *_args: object, **_kwargs: object) -> None:
            pass

        def set_subagents(self, *_args: object, **_kwargs: object) -> None:
            pass

        def clear_subagents(self) -> None:
            pass

        async def __aenter__(self) -> _FakeHost:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        def __getattr__(self, _name: str):
            # Stub remaining TerminalHost setup methods (add_overlay,
            # set_subagent_handler, etc.) that aren't under test here.
            return lambda *_a, **_kw: None

        async def run(self, on_input) -> None:
            # Wait for the first replayed approval prompt, approve it; verify the
            # second prompt did NOT auto-refuse the first and appears right after.
            await asyncio.wait_for(prompt_ready_1.wait(), timeout=2.0)
            assert prompted_messages == ["First approval"]
            await on_input("y")
            await asyncio.wait_for(prompt_ready_2.wait(), timeout=2.0)
            assert prompted_messages == ["First approval", "Second approval"]
            await on_input("n")
            # Yield briefly so the second resolve_elicitation POST completes.
            for _ in range(20):
                if len(resolve_calls) >= 2:
                    break
                await asyncio.sleep(0.01)
            stream_gate.set()

    fake_host = _FakeHost()
    monkeypatch.setattr(repl_mod, "TerminalHost", lambda **_kw: fake_host)
    monkeypatch.setattr(
        repl_mod,
        "_list_all_conversation_items",
        AsyncMock(return_value=[]),
    )

    await repl_mod.run_repl(
        client=client,
        agent_name="polly",
        tool_handler=None,
        resume_conversation_id="conv_parent",
        attach_only=True,
    )

    # elicit_1 routed to conv_child_1 with accept; elicit_2 routed to conv_parent
    # with decline; elicit_already_done was skipped because SSE resolved it first.
    assert resolve_calls == [
        ("conv_child_1", "elicit_1", {"action": "accept"}),
        ("conv_parent", "elicit_2", {"action": "decline"}),
    ]
