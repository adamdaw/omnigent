"""Tests for hard routing constraints vs preferences and pre-dispatch enforcement."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from omnigent.runner import tool_dispatch
from omnigent.runner.subagent_routing import SubagentRouteRequest, resolve_subagent_route
from omnigent.server.routes._sessions.helpers import _handle_advise_models_mcp
from omnigent.server.routing_constraints import (
    HARD_CONSTRAINTS,
    SOFT_PREFERENCES,
    RoutingConstraints,
    filter_eligible_candidates,
    model_vendor_family,
    no_eligible_worker_error,
    validate_routing_decision,
)
from omnigent.server.smart_routing import RoutingResult, route_session_harness
from tests.server.helpers import FakeCaps, FakeRoutingClient


@pytest.fixture(autouse=True)
def _disable_harness_cli_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests on routing constraints rather than host CLI availability."""
    monkeypatch.setattr(
        "omnigent.onboarding.harness_install.missing_harness_cli",
        lambda _harness: None,
    )


# ── 1. Classification & model vendor family resolution ──────────────────────


def test_hard_constraints_and_soft_preferences_are_distinct() -> None:
    assert HARD_CONSTRAINTS.isdisjoint(SOFT_PREFERENCES)
    assert {"availability", "reviewer_independence", "escalation", "vendor_policy"} <= (
        HARD_CONSTRAINTS
    )
    assert {"cost_tier", "latency", "subscription_headroom"} <= SOFT_PREFERENCES


@pytest.mark.parametrize(
    ("model", "harness", "expected"),
    [
        ("claude-opus-5-5", "claude-native", "anthropic"),
        ("databricks-claude-sonnet-5", "pi", "anthropic"),
        ("gpt-6-astra", "codex-native", "openai"),
        ("gpt-6.1-sol", None, "openai"),
        ("gemini-3.1-pro-high", "antigravity-native", "google"),
        ("gemma4:26b-mlx", "pi", "google"),
        ("moonshotai/kimi-k3.1-pro", "hermes-native", "moonshot"),
        ("minimax/minimax-m4", "hermes-native", "minimax"),
        ("deepseek/deepseek-v4.1-flash", "hermes-native", "deepseek"),
        ("z-ai/glm-5.4", "hermes-native", "zai"),
        ("system.ai.glm-5-2", "codex-native", "zai"),
        ("local-vllm/qwen38-flash-next", "pi", "alibaba"),
        # Server prefix ``llamaswap/`` must not misclassify Qwen as Meta.
        ("llamaswap/qwen", "pi", "alibaba"),
        # Nested proxy/provider prefixes still resolve the inner vendor prefix.
        ("local-proxy/z-ai/glm-5.4", "pi", "zai"),
        ("local-gpu/muse-glimmer-30b-dflash", "pi", "meta"),
        ("local-gpu/laguna-s-2.1", "pi", "poolside"),
        # Model family wins over tool/harness (agy running Claude is Anthropic).
        ("claude-opus-5-5", "agy", "anthropic"),
        # Single-vendor harness fallback when model is omitted.
        (None, "claude-native", "anthropic"),
        (None, "antigravity-native", "google"),
        # Multi-family / multi-model harnesses with no model -> unknown vendor (fail closed).
        # Codex supports GPT, GLM, and Kimi, so model-less Codex cannot imply OpenAI.
        (None, "codex-native", None),
        (None, "codex", None),
        (None, "pi", None),
        (None, "hermes-native", None),
    ],
)
def test_model_vendor_family_classification(
    model: str | None, harness: str | None, expected: str | None
) -> None:
    assert model_vendor_family(model, harness=harness) == expected


# ── 2. Direct validator coverage: valid vs violating each hard constraint ───


def test_validate_availability_accepts_ready_and_rejects_unready_harnesses() -> None:
    readiness = {
        "claude-native": True,
        "codex-native": "needs-auth",
        "opencode-native": "binary-missing",
        "cursor-native": False,
    }
    constraints = RoutingConstraints(configured_harnesses=readiness)

    ok = validate_routing_decision(
        harness="claude-native", model="claude-opus-5-5", constraints=constraints
    )
    assert ok.ok is True

    bad_auth = validate_routing_decision(
        harness="codex-native", model="gpt-6-astra", constraints=constraints
    )
    assert bad_auth.ok is False
    assert bad_auth.violations[0].constraint == "availability"
    assert "needs-auth" in bad_auth.error_message()

    bad_bin = validate_routing_decision(
        harness="opencode-native", model="gpt-6-astra", constraints=constraints
    )
    assert bad_bin.ok is False
    assert "binary-missing" in bad_bin.error_message()


def test_validate_cross_vendor_reviewer_independence() -> None:
    constraints = RoutingConstraints.from_payload(
        {"purpose": "review", "implementer_model": "claude-opus-5-5"}
    )
    assert constraints is not None
    assert constraints.require_cross_vendor_review is True

    # Valid: OpenAI reviewing Anthropic.
    ok_gpt = validate_routing_decision(
        harness="codex-native", model="gpt-6-astra", constraints=constraints
    )
    assert ok_gpt.ok is True

    # Valid: Moonshot Kimi reviewing Anthropic.
    ok_kimi = validate_routing_decision(
        harness="hermes-native", model="moonshotai/kimi-k3.1-pro", constraints=constraints
    )
    assert ok_kimi.ok is True

    # Violation: Anthropic reviewing Anthropic.
    same_vendor = validate_routing_decision(
        harness="claude-native", model="claude-sonnet-5", constraints=constraints
    )
    assert same_vendor.ok is False
    assert same_vendor.violations[0].constraint == "reviewer_independence"
    assert "anthropic" in same_vendor.error_message()

    # Violation: different tool (`pi`), still same model vendor (Anthropic).
    same_vendor_other_tool = validate_routing_decision(
        harness="pi", model="claude-sonnet-5", constraints=constraints
    )
    assert same_vendor_other_tool.ok is False
    assert same_vendor_other_tool.violations[0].constraint == "reviewer_independence"

    # Violation: multi-model tool with no model (unknown vendor fails closed).
    unknown_reviewer = validate_routing_decision(harness="pi", model=None, constraints=constraints)
    assert unknown_reviewer.ok is False
    assert unknown_reviewer.violations[0].constraint == "reviewer_independence"
    assert "unknown vendor" in unknown_reviewer.error_message()


def test_validate_local_cross_family_and_kimi_vs_gpt_independence() -> None:
    qwen_review = RoutingConstraints(
        purpose="review",
        require_cross_vendor_review=True,
        implementer_model="local-vllm/qwen38-flash-next",
    )
    assert (
        validate_routing_decision(
            harness="pi", model="local-gpu/muse-glimmer-30b-dflash", constraints=qwen_review
        ).ok
        is True
    )
    assert (
        validate_routing_decision(
            harness="pi", model="local-vllm/qwen38-27b", constraints=qwen_review
        ).ok
        is False
    )

    gpt_review = RoutingConstraints(
        purpose="review",
        require_cross_vendor_review=True,
        implementer_model="gpt-6-astra",
    )
    assert (
        validate_routing_decision(
            harness="hermes-native", model="moonshotai/kimi-k3.1-pro", constraints=gpt_review
        ).ok
        is True
    )


def test_validate_cross_vendor_fails_closed_when_implementer_vendor_unknown() -> None:
    constraints = RoutingConstraints(
        purpose="review",
        require_cross_vendor_review=True,
        implementer_harness="pi",
    )
    res = validate_routing_decision(
        harness="codex-native", model="gpt-6-astra", constraints=constraints
    )
    assert res.ok is False
    assert res.violations[0].constraint == "reviewer_independence"
    assert "implementer" in res.error_message()


def test_validate_vendor_policy_allowlist_and_denylist() -> None:
    # Domain-bias / non-Claude denylist.
    no_claude = RoutingConstraints(disallowed_vendors=frozenset({"anthropic"}))
    assert (
        validate_routing_decision(
            harness="claude-native", model="claude-opus-5-5", constraints=no_claude
        ).ok
        is False
    )
    assert (
        validate_routing_decision(
            harness="antigravity-native", model="gemini-3.1-pro-high", constraints=no_claude
        ).ok
        is True
    )

    # Strict allowlist fails closed for unknown vendors too.
    local_only = RoutingConstraints(allowed_vendors=frozenset({"alibaba", "meta"}))
    assert (
        validate_routing_decision(
            harness="pi", model="local-vllm/qwen38-flash-next", constraints=local_only
        ).ok
        is True
    )
    assert (
        validate_routing_decision(
            harness="codex-native", model="gpt-6-astra", constraints=local_only
        ).ok
        is False
    )
    assert validate_routing_decision(harness="pi", model=None, constraints=local_only).ok is False

    # Denylist also fails closed when effective vendor is unknown (multi-model/model-less Codex).
    assert validate_routing_decision(harness="pi", model=None, constraints=no_claude).ok is False
    assert (
        validate_routing_decision(harness="codex-native", model=None, constraints=no_claude).ok
        is False
    )


def test_model_less_codex_fails_closed_against_glm_implementer() -> None:
    glm_review = RoutingConstraints(
        purpose="review",
        require_cross_vendor_review=True,
        implementer_model="system.ai.glm-5-2",
    )
    # Model-less Codex could default to GLM, so it must fail closed.
    res_unknown = validate_routing_decision(
        harness="codex-native", model=None, constraints=glm_review
    )
    assert res_unknown.ok is False
    assert res_unknown.violations[0].constraint == "reviewer_independence"
    assert "unknown vendor" in res_unknown.error_message()

    # Explicit GPT model on Codex passes against GLM implementer.
    assert (
        validate_routing_decision(
            harness="codex-native", model="gpt-6-astra", constraints=glm_review
        ).ok
        is True
    )
    # Explicit GLM model on Codex fails against GLM implementer.
    assert (
        validate_routing_decision(
            harness="codex-native", model="system.ai.glm-5-2", constraints=glm_review
        ).ok
        is False
    )


def test_from_payload_rejects_malformed_readiness_and_contradictory_implementer() -> None:
    with pytest.raises(ValueError, match="configured_harnesses"):
        RoutingConstraints.from_payload({"configured_harnesses": "needs-auth"})

    with pytest.raises(ValueError, match="contradictory implementer identity"):
        RoutingConstraints.from_payload(
            {
                "purpose": "review",
                "implementer_model": "claude-opus-5-5",
                "implementer_vendor": "openai",
            }
        )

    # Non-contradictory pair succeeds and prefers implementer_model vendor.
    ok = RoutingConstraints.from_payload(
        {
            "purpose": "review",
            "implementer_model": "claude-opus-5-5",
            "implementer_vendor": "anthropic",
        }
    )
    assert ok is not None
    assert ok.resolved_implementer_vendor() == "anthropic"


def test_validate_escalation_retry_limits_and_excluded_models() -> None:
    # Default max_same_model_retries=1: 1 prior attempt allows 1 retry; 2 forbids retrying.
    constraints = RoutingConstraints(
        disallowed_models=frozenset({"databricks-claude-sonnet-5"}),
        prior_model_attempts={"gpt-6.1-sol": 2, "gpt-6-astra": 1},
    )
    assert (
        validate_routing_decision(
            harness="claude-native", model="claude-sonnet-5", constraints=constraints
        ).ok
        is False
    )
    sol_res = validate_routing_decision(
        harness="codex-native", model="gpt-6.1-sol", constraints=constraints
    )
    assert sol_res.ok is False
    assert sol_res.violations[0].constraint == "escalation"
    assert "max_same_model_retries=1" in sol_res.error_message()

    # 1 prior attempt <= max_same_model_retries=1 -> allowed.
    assert (
        validate_routing_decision(
            harness="codex-native", model="gpt-6-astra", constraints=constraints
        ).ok
        is True
    )

    # Explicit max_same_model_retries=0 forbids any repeat on a previously tried model.
    zero_retry = RoutingConstraints(
        prior_model_attempts={"gpt-6-astra": 1},
        max_same_model_retries=0,
    )
    assert (
        validate_routing_decision(
            harness="codex-native", model="gpt-6-astra", constraints=zero_retry
        ).ok
        is False
    )

    # Model-less dispatch fails closed when disallowed_models or exhausted retries are active.
    assert (
        validate_routing_decision(harness="codex-native", model=None, constraints=constraints).ok
        is False
    )
    assert (
        validate_routing_decision(
            harness="codex-native",
            model=None,
            constraints=RoutingConstraints(disallowed_models=frozenset({"gpt-6-astra"})),
        ).ok
        is False
    )
    assert (
        validate_routing_decision(harness="codex-native", model=None, constraints=zero_retry).ok
        is False
    )
    # When no model has exceeded max_same_model_retries yet, model=None is not falsely blocked.
    under_limit = RoutingConstraints(
        prior_model_attempts={"gpt-6-astra": 1},
        max_same_model_retries=1,
    )
    assert (
        validate_routing_decision(harness="codex-native", model=None, constraints=under_limit).ok
        is True
    )
    # Equivalent model spellings split across keys must aggregate before checking exhaustion,
    # including unknown-vendor model aliases.
    split_aliases = RoutingConstraints(
        prior_model_attempts={"gpt-5.5": 1, "gpt-5-5": 1},
        max_same_model_retries=1,
    )
    assert (
        validate_routing_decision(harness="codex-native", model=None, constraints=split_aliases).ok
        is False
    )
    unknown_aliases = RoutingConstraints(
        prior_model_attempts={"acme-x1.0": 1, "acme-x1-0": 1},
        max_same_model_retries=1,
    )
    assert (
        validate_routing_decision(harness="pi", model=None, constraints=unknown_aliases).ok
        is False
    )


def test_serialization_preserves_explicit_cross_vendor_opt_out() -> None:
    from omnigent.runner.subagent_routing import (
        ROUTING_CONSTRAINTS_LABEL_KEY,
        encode_routing_constraints_label,
        parse_routing_constraints_label,
    )

    opt_out = RoutingConstraints.from_payload(
        {
            "purpose": "review",
            "implementer_model": "claude-opus-5-5",
            "require_cross_vendor_review": False,
            "disallowed_models": ["system.ai.gpt-5-4"],
        }
    )
    assert opt_out is not None
    assert opt_out.require_cross_vendor_review is False

    # Round-trip through to_payload() / from_payload() and session label encoding.
    round_tripped = RoutingConstraints.from_payload(opt_out.to_payload())
    assert round_tripped is not None
    assert round_tripped.require_cross_vendor_review is False
    assert round_tripped.disallowed_models == frozenset({"system.ai.gpt-5-4"})

    encoded = encode_routing_constraints_label(opt_out)
    from_label = parse_routing_constraints_label({ROUTING_CONSTRAINTS_LABEL_KEY: encoded})
    assert from_label is not None
    assert from_label.require_cross_vendor_review is False
    assert (
        validate_routing_decision(
            harness="claude-native",
            model="claude-sonnet-5",
            constraints=from_label,
        ).ok
        is True
    )


def test_inner_subagent_router_hook_forwards_constraints_and_fails_closed(tmp_path: Any) -> None:
    from omnigent.inner.hook_scripts import subagent_router as hook_mod

    tool_input = {
        "description": "Review auth diff",
        "prompt": "Check auth changes",
        "subagent_type": "reviewer",
        "purpose": "review",
        "routing_constraints": {"implementer_model": "claude-opus-5-5"},
    }
    req_body = hook_mod.build_route_request(
        tool_input,
        harness="claude-native",
        parent_model="claude-sonnet-5",
        task_keys=("subagent_type",),
        include_prompt=True,
        prompt_keys=("prompt",),
        description_keys=("description",),
    )
    assert req_body["purpose"] == "review"
    assert req_body["routing_constraints"] == {"implementer_model": "claude-opus-5-5"}

    payload = {"tool_name": "Agent", "tool_input": tool_input}
    # 1. Missing router advertisement fails closed when hard constraints are active.
    missing_out = hook_mod.route_pre_tool_use(
        payload,
        harness="claude-native",
        router_dir=tmp_path,
        task_keys=("subagent_type",),
        include_prompt=True,
        prompt_keys=("prompt",),
        description_keys=("description",),
    )
    assert missing_out is not None
    assert missing_out["hookSpecificOutput"]["permissionDecision"] == "deny"

    # 2. Loopback transport failure fails closed when hard constraints are active.
    (tmp_path / hook_mod.ADVERTISEMENT_FILE).write_text(
        json.dumps(
            {
                "url": "http://127.0.0.1:1",
                "token": "secret",
                "session_id": "conv_1",
                "pid": 1,
            }
        ),
        encoding="utf-8",
    )
    with patch.object(hook_mod, "request_decision", return_value=None):
        with patch.object(
            hook_mod,
            "read_router_endpoint",
            return_value=hook_mod.RouterEndpoint(
                url="http://127.0.0.1:1", token="secret", session_id="conv_1"
            ),
        ):
            failed_out = hook_mod.route_pre_tool_use(
                payload,
                harness="claude-native",
                router_dir=tmp_path,
                task_keys=("subagent_type",),
                include_prompt=True,
                prompt_keys=("prompt",),
                description_keys=("description",),
            )
    assert failed_out is not None
    assert failed_out["hookSpecificOutput"]["permissionDecision"] == "deny"

    # 3. Malformed empty JSON response ({}) fails closed when hard constraints are active.
    with patch.object(hook_mod, "request_decision", return_value={}):
        with patch.object(
            hook_mod,
            "read_router_endpoint",
            return_value=hook_mod.RouterEndpoint(
                url="http://127.0.0.1:1", token="secret", session_id="conv_1"
            ),
        ):
            malformed_out = hook_mod.route_pre_tool_use(
                payload,
                harness="claude-native",
                router_dir=tmp_path,
                task_keys=("subagent_type",),
                include_prompt=True,
                prompt_keys=("prompt",),
                description_keys=("description",),
            )
    assert malformed_out is not None
    assert malformed_out["hookSpecificOutput"]["permissionDecision"] == "deny"

    # 4. Whitespace-padded purpose and routing_constraints precedence match server parsing.
    ws_payload = {
        "tool_name": "Agent",
        "tool_input": {
            "prompt": "Check auth changes",
            "purpose": " review ",
            "routing_constraints": {"implementer_model": "claude-opus-5-5"},
            "constraints": {"require_cross_vendor_review": False},
        },
    }
    ws_out = hook_mod.route_pre_tool_use(
        ws_payload,
        harness="claude-native",
        router_dir=tmp_path / "absent",
        task_keys=("subagent_type",),
        include_prompt=True,
        prompt_keys=("prompt",),
        description_keys=("description",),
    )
    assert ws_out is not None
    assert ws_out["hookSpecificOutput"]["permissionDecision"] == "deny"

    # 5. Unconstrained spawn still fails open (returns None) on transport failure.
    unconstrained = {"tool_name": "Agent", "tool_input": {"prompt": "explore repo"}}
    with patch.object(hook_mod, "request_decision", return_value=None):
        with patch.object(
            hook_mod,
            "read_router_endpoint",
            return_value=hook_mod.RouterEndpoint(
                url="http://127.0.0.1:1", token="secret", session_id="conv_1"
            ),
        ):
            open_out = hook_mod.route_pre_tool_use(
                unconstrained,
                harness="claude-native",
                router_dir=tmp_path,
                task_keys=("subagent_type",),
                include_prompt=True,
                prompt_keys=("prompt",),
                description_keys=("description",),
            )
    assert open_out is None


def test_turn_route_decision_deny_and_native_hooks_block(tmp_path: Any, capsys: Any) -> None:
    from omnigent.harnesses.claude_native import hook as claude_hook
    from omnigent.harnesses.codex_native import hook as codex_hook
    from omnigent.inner.hook_scripts.subagent_router import RouterEndpoint
    from omnigent.runner.turn_routing import (
        TurnRouteDecision,
        turn_routing_marker_present,
        write_turn_routing_marker,
    )

    # 1. TurnRouteDecision preserves action="deny" and constrained=True through payload round-trip.
    denied = TurnRouteDecision(
        action="deny",
        rationale="Routing constraint violation: disallowed",
        terminal=False,
        constrained=True,
    )
    parsed = TurnRouteDecision.from_payload(denied.to_payload())
    assert parsed.action == "deny"
    assert parsed.constrained is True
    assert "disallowed" in parsed.rationale

    # 2. Constrained marker still signals replay presence, but never fast-skips hooks.
    assert write_turn_routing_marker(
        tmp_path, session_id="conv_1", decision_id="d1", constrained=True
    )
    assert turn_routing_marker_present(tmp_path, "conv_1") is True
    assert turn_routing_marker_present(tmp_path, "conv_1", honor_fast_skip=True) is False

    import io

    # 3. Claude route-turn hook emits blocking JSON on action="deny".
    fake_ep = RouterEndpoint(url="http://127.0.0.1:1", token="tok", session_id="conv_1")
    with (
        patch(
            "sys.stdin",
            io.StringIO(json.dumps({"prompt": "run prohibited turn", "model": "claude-sonnet-5"})),
        ),
        patch(
            "omnigent.inner.hook_scripts.subagent_router.read_router_endpoint",
            return_value=fake_ep,
        ),
        patch.object(claude_hook, "_route_turn_post", return_value=denied.to_payload()),
    ):
        rc = claude_hook._main_route_turn(
            ["--bridge-dir", str(tmp_path), "--harness", "claude-native"]
        )
    assert rc == 0
    claude_out = json.loads(capsys.readouterr().out)
    assert claude_out["decision"] == "block"
    assert "disallowed" in claude_out["reason"]

    # 4. Codex route-turn hook blocks on action="deny" AND on failed model switch when constrained.
    with (
        patch(
            "sys.stdin",
            io.StringIO(json.dumps({"prompt": "run prohibited turn", "model": "gpt-5-4"})),
        ),
        patch(
            "omnigent.inner.hook_scripts.subagent_router.read_router_endpoint",
            return_value=fake_ep,
        ),
        patch.object(codex_hook, "_post_json", return_value=denied.to_payload()),
    ):
        rc = codex_hook._main_route_turn(
            ["--bridge-dir", str(tmp_path), "--harness", "codex-native"]
        )
    assert rc == 0
    codex_deny = json.loads(capsys.readouterr().out)
    assert codex_deny["decision"] == "block"

    routed_constrained = TurnRouteDecision(
        action="route",
        model="gpt-5-5",
        rationale="compliant",
        terminal=False,
        constrained=True,
    )
    with (
        patch(
            "sys.stdin",
            io.StringIO(json.dumps({"prompt": "review diff", "model": "gpt-5-4"})),
        ),
        patch(
            "omnigent.inner.hook_scripts.subagent_router.read_router_endpoint",
            return_value=fake_ep,
        ),
        patch.object(codex_hook, "_post_json", return_value=routed_constrained.to_payload()),
        patch.object(codex_hook, "_apply_thread_model", return_value="switch failed"),
    ):
        rc = codex_hook._main_route_turn(
            ["--bridge-dir", str(tmp_path), "--harness", "codex-native"]
        )
    assert rc == 0
    codex_fail_switch = json.loads(capsys.readouterr().out)
    assert codex_fail_switch["decision"] == "block"
    assert "switch failed" in codex_fail_switch["reason"]


def test_filter_eligible_candidates_surfaces_actionable_reasons_when_empty() -> None:
    candidates = {
        "claude-native": ["claude-opus-5-5"],
        "codex-native": ["gpt-6-astra"],
    }
    constraints = RoutingConstraints(
        purpose="review",
        require_cross_vendor_review=True,
        implementer_model="claude-opus-5-5",
        configured_harnesses={"claude-native": True, "codex-native": "needs-auth"},
    )
    eligible, reasons = filter_eligible_candidates(candidates, constraints)
    assert eligible == {}
    msg = no_eligible_worker_error(reasons)
    assert "No eligible worker" in msg
    assert "needs-auth" in msg
    assert "anthropic" in msg


# ── 3. Router & sys_advise_models post-recommendation enforcement ───────────


@pytest.mark.asyncio
async def test_route_session_harness_enforces_hard_constraints_and_rejects_violating_pick() -> (
    None
):
    # Router ignores offered candidates and tries to return same-vendor Claude for a review.
    bad_client = FakeRoutingClient(
        RoutingResult(model="claude-opus-5-5", rationale="strongest", harness="claude-sdk")
    )
    caps = FakeCaps(routing_client=bad_client)
    constraints = RoutingConstraints(
        purpose="review",
        require_cross_vendor_review=True,
        implementer_model="claude-sonnet-5",
    )
    catalog = {
        "claude-sdk": ["claude-opus-5-5"],
        "codex": ["gpt-6-astra"],
    }
    with patch("omnigent.runtime._globals._caps", new=caps):
        harness, model, verdict, err = await route_session_harness(
            "review auth PR",
            catalog=catalog,
            gateway_backed=False,
            allow_static_fallback=False,
            constraints=constraints,
        )

    assert harness is None
    assert model is None
    assert verdict is None
    assert err is not None
    # Offered candidates were filtered to codex only; router's rogue claude pick was rejected.
    assert list(bad_client.calls[0][1].keys()) == ["codex"]

    # Valid cross-vendor recommendation succeeds.
    good_client = FakeRoutingClient(
        RoutingResult(model="gpt-6-astra", rationale="independent GPT review", harness="codex")
    )
    with patch("omnigent.runtime._globals._caps", new=FakeCaps(routing_client=good_client)):
        harness, model, verdict, err = await route_session_harness(
            "review auth PR",
            catalog=catalog,
            gateway_backed=False,
            allow_static_fallback=False,
            constraints=constraints,
        )

    assert err is None
    assert harness == "codex"
    assert model == "gpt-6-astra"
    assert verdict is not None


@pytest.mark.asyncio
async def test_route_session_harness_fails_actionably_when_no_eligible_worker_exists() -> None:
    client = FakeRoutingClient(
        RoutingResult(model="claude-opus-5-5", rationale="should not be called")
    )
    constraints = RoutingConstraints(
        purpose="review",
        require_cross_vendor_review=True,
        implementer_model="claude-sonnet-5",
        configured_harnesses={"claude-sdk": True, "codex": "binary-missing"},
    )
    catalog = {"claude-sdk": ["claude-opus-5-5"], "codex": ["gpt-6-astra"]}
    with patch("omnigent.runtime._globals._caps", new=FakeCaps(routing_client=client)):
        harness, model, verdict, err = await route_session_harness(
            "review auth PR",
            catalog=catalog,
            gateway_backed=False,
            allow_static_fallback=False,
            constraints=constraints,
        )

    assert client.calls == []
    assert harness is None and model is None and verdict is None
    assert err is not None
    assert "No eligible worker" in err
    assert "binary-missing" in err


@pytest.mark.asyncio
async def test_advise_models_mcp_enforces_cross_vendor_and_rejects_violating_verdict() -> None:
    conv = SimpleNamespace(agent_id=None, host_id=None)

    # 1. Valid cross-vendor pick: Claude filtered out, Codex selected.
    good_client = FakeRoutingClient(
        RoutingResult(model="gpt-6-astra", rationale="cross-vendor review", harness="codex")
    )
    with patch(
        "omnigent.server.routes._sessions.helpers.get_caps",
        return_value=FakeCaps(routing_client=good_client),
    ):
        resp = await _handle_advise_models_mcp(
            1,
            conv,
            {
                "tasks": [
                    {
                        "title": "review-auth",
                        "task": "Review the auth diff",
                        "purpose": "review",
                        "implementer_model": "claude-opus-5-5",
                        "agents": [
                            {"agent": "claude_code", "models": ["claude-opus-5-5"]},
                            {"agent": "codex", "models": ["gpt-6-astra"]},
                        ],
                    }
                ]
            },
            None,
        )
    payload = json.loads(json.loads(resp.body)["result"]["content"][0]["text"])
    rec = payload["recommendations"][0]
    assert rec["agent"] == "codex"
    assert rec["model"] == "gpt-6-astra"
    assert "rejected" not in rec

    # 2. Rogue router verdict returning same vendor is rejected post-recommendation.
    rogue_client = FakeRoutingClient(
        RoutingResult(model="claude-opus-5-5", rationale="rogue pick", harness="claude_code")
    )
    with patch(
        "omnigent.server.routes._sessions.helpers.get_caps",
        return_value=FakeCaps(routing_client=rogue_client),
    ):
        resp_bad = await _handle_advise_models_mcp(
            2,
            conv,
            {
                "tasks": [
                    {
                        "title": "review-auth",
                        "task": "Review the auth diff",
                        "purpose": "review",
                        "implementer_model": "claude-opus-5-5",
                        "agents": [
                            {"agent": "claude_code", "models": ["claude-opus-5-5"]},
                            {"agent": "codex", "models": ["gpt-6-astra"]},
                        ],
                    }
                ]
            },
            None,
        )
    rec_bad = json.loads(json.loads(resp_bad.body)["result"]["content"][0]["text"])[
        "recommendations"
    ][0]
    assert rec_bad["rejected"] is True
    assert rec_bad["agent"] is None
    assert rec_bad["model"] is None
    assert "reviewer_independence" in rec_bad["error"]

    # 3. No eligible worker exists -> actionable rejection without calling router.
    unused_client = FakeRoutingClient(RoutingResult(model="claude-opus-5-5", rationale="unused"))
    with patch(
        "omnigent.server.routes._sessions.helpers.get_caps",
        return_value=FakeCaps(routing_client=unused_client),
    ):
        resp_none = await _handle_advise_models_mcp(
            3,
            conv,
            {
                "tasks": [
                    {
                        "title": "review-only-claude",
                        "task": "Review the auth diff",
                        "purpose": "review",
                        "implementer_model": "claude-opus-5-5",
                        "agents": [
                            {"agent": "claude_code", "models": ["claude-opus-5-5"]},
                        ],
                    }
                ]
            },
            None,
        )
    rec_none = json.loads(json.loads(resp_none.body)["result"]["content"][0]["text"])[
        "recommendations"
    ][0]
    assert unused_client.calls == []
    assert rec_none["rejected"] is True
    assert "No eligible worker" in rec_none["error"]


# ── 4. PreToolUse subagent_routing hook hard-constraint enforcement ─────────


@pytest.mark.asyncio
async def test_subagent_route_denies_hard_constraint_violations_even_on_fail_open() -> None:
    constraints = RoutingConstraints(
        purpose="review",
        require_cross_vendor_review=True,
        implementer_model="claude-opus-5-5",
    )

    # 1. Explicit same-vendor review request is denied.
    req_explicit = SubagentRouteRequest(
        harness="claude-native",
        task_name="reviewer",
        prompt="review diff",
        requested_model="databricks-claude-sonnet-5",
        constraints=constraints,
    )
    decision_explicit = await resolve_subagent_route(
        "conv_1",
        req_explicit,
        caps=FakeCaps(routing_client=None),
        catalog={"self": ["databricks-claude-sonnet-5"]},
    )
    assert decision_explicit.action == "deny"
    assert "reviewer_independence" in decision_explicit.rationale

    # 2. Router unavailable (fail-open) with eligible candidates still reaches the
    # unavailable-router branch and denies because fallback parent_model violates
    # review independence.
    req_outage = SubagentRouteRequest(
        harness="claude-native",
        task_name="reviewer",
        prompt="review diff",
        parent_model="databricks-claude-sonnet-5",
        constraints=constraints,
    )
    decision_outage = await resolve_subagent_route(
        "conv_1",
        req_outage,
        caps=FakeCaps(routing_client=None),
        available_models={
            "claude-native": ["databricks-claude-sonnet-5"],
            "codex-native": ["system.ai.gpt-5-5"],
        },
        cross_harness=True,
    )
    assert decision_outage.action == "deny"
    assert "reviewer_independence" in decision_outage.rationale

    # 2b. Fork keeping a violating parent_model is denied instead of bypassing constraints.
    req_fork_bad = SubagentRouteRequest(
        harness="claude-native",
        task_name="reviewer-fork",
        prompt="review diff",
        fork=True,
        parent_model="databricks-claude-sonnet-5",
        constraints=constraints,
    )
    decision_fork_bad = await resolve_subagent_route(
        "conv_1",
        req_fork_bad,
        caps=FakeCaps(routing_client=None),
    )
    assert decision_fork_bad.action == "deny"
    assert "reviewer_independence" in decision_fork_bad.rationale

    # 2c. Fork keeping a compliant cross-vendor parent_model is allowed.
    req_fork_ok = SubagentRouteRequest(
        harness="codex-native",
        task_name="reviewer-fork",
        prompt="review diff",
        fork=True,
        parent_model="gpt-6-astra",
        constraints=constraints,
    )
    decision_fork_ok = await resolve_subagent_route(
        "conv_1",
        req_fork_ok,
        caps=FakeCaps(routing_client=None),
    )
    assert decision_fork_ok.action == "allow"
    assert decision_fork_ok.model == "gpt-6-astra"

    # 3. Auto-harness with eligible counterpart allows cross-vendor redirect.
    good_client = FakeRoutingClient(
        RoutingResult(model="system.ai.gpt-5-5", rationale="independent review", harness="codex")
    )
    req_cross = SubagentRouteRequest(
        harness="claude-native",
        task_name="reviewer",
        prompt="review diff",
        parent_model="databricks-claude-sonnet-5",
        constraints=constraints,
    )
    decision_cross = await resolve_subagent_route(
        "conv_1",
        req_cross,
        caps=FakeCaps(routing_client=good_client),
        available_models={
            "claude-native": ["databricks-claude-sonnet-5"],
            "codex-native": ["system.ai.gpt-5-5"],
        },
        cross_harness=True,
    )
    assert decision_cross.action == "redirect"
    assert decision_cross.harness == "codex-native"
    assert decision_cross.model == "system.ai.gpt-5-5"


# ── 5. Pre-dispatch sys_session_send enforcement ────────────────────────────


def _mock_dispatch_server(created: list[dict[str, Any]]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/sessions":
            created.append(json.loads(request.content))
            return httpx.Response(201, json={"id": "conv_child"})
        if request.method == "POST" and request.url.path.endswith("/events"):
            return httpx.Response(202, json={"queued": True})
        if request.method == "GET" and request.url.path == "/v1/sessions/conv_parent":
            return httpx.Response(200, json={"agent_id": "agent_parent"})
        if request.method == "GET" and "child_sessions" in request.url.path:
            return httpx.Response(200, json={"data": [], "has_more": False})
        return httpx.Response(200, json={})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://server")


@pytest.mark.asyncio
async def test_sys_session_send_blocks_same_vendor_review_before_launch() -> None:
    spec = SimpleNamespace(
        sub_agents=[
            SimpleNamespace(
                name="claude_code",
                id="agent_claude",
                executor=SimpleNamespace(type="omnigent", config={"harness": "claude-native"}),
            ),
            SimpleNamespace(
                name="codex",
                id="agent_codex",
                executor=SimpleNamespace(type="omnigent", config={"harness": "codex-native"}),
            ),
            SimpleNamespace(
                name="pi",
                id="agent_pi",
                executor=SimpleNamespace(type="omnigent", config={"harness": "pi"}),
            ),
        ]
    )
    created: list[dict[str, Any]] = []
    async with _mock_dispatch_server(created) as client:
        # 1. Same-vendor Claude reviewer for Claude implementer -> blocked before launch.
        blocked = await tool_dispatch._execute_subagent_tool(
            {
                "agent": "claude_code",
                "title": "review-auth",
                "args": {
                    "input": "Review diff",
                    "purpose": "review",
                    "model": "claude-sonnet-5",
                    "routing_constraints": {"implementer_model": "claude-opus-5-5"},
                },
            },
            server_client=client,
            conversation_id="conv_parent",
            agent_spec=spec,  # type: ignore[arg-type]
            session_inbox=asyncio.Queue(),
        )
        assert created == []
        assert "rejected" in blocked
        assert "reviewer_independence" in blocked

        # 2. Multi-model pi reviewer with no model -> fails closed before launch.
        blocked_pi = await tool_dispatch._execute_subagent_tool(
            {
                "agent": "pi",
                "title": "review-auth-pi",
                "args": {
                    "input": "Review diff",
                    "purpose": "review",
                    "routing_constraints": {"implementer_model": "claude-opus-5-5"},
                },
            },
            server_client=client,
            conversation_id="conv_parent",
            agent_spec=spec,  # type: ignore[arg-type]
            session_inbox=asyncio.Queue(),
        )
        assert created == []
        assert "unknown vendor" in blocked_pi

        # 3. Escalation violation -> blocked before launch.
        blocked_esc = await tool_dispatch._execute_subagent_tool(
            {
                "agent": "codex",
                "title": "retry-fix",
                "args": {
                    "input": "Fix failing test",
                    "purpose": "implement",
                    "model": "gpt-6.1-sol",
                    "routing_constraints": {
                        "prior_model_attempts": {"gpt-6.1-sol": 2},
                        "max_same_model_retries": 1,
                    },
                },
            },
            server_client=client,
            conversation_id="conv_parent",
            agent_spec=spec,  # type: ignore[arg-type]
            session_inbox=asyncio.Queue(),
        )
        assert created == []
        assert "escalation" in blocked_esc

        # 4. Valid independent GPT reviewer for Claude implementer -> launches cleanly.
        allowed = await tool_dispatch._execute_subagent_tool(
            {
                "agent": "codex",
                "title": "review-auth-gpt",
                "args": {
                    "input": "Review diff",
                    "purpose": "review",
                    "model": "gpt-6-astra",
                    "routing_constraints": {"implementer_model": "claude-opus-5-5"},
                },
            },
            server_client=client,
            conversation_id="conv_parent",
            agent_spec=spec,  # type: ignore[arg-type]
            session_inbox=asyncio.Queue(),
        )
        assert json.loads(allowed)["status"] == "launching"
        assert len(created) == 1
        assert created[0]["model_override"] == "gpt-6-astra"
        # Hard constraints are persisted on the created child's labels so server-side
        # routing cannot later swap in a forbidden model.
        from omnigent.runner.subagent_routing import (
            ROUTING_CONSTRAINTS_LABEL_KEY,
            parse_routing_constraints_label,
        )

        persisted_labels = created[0]["labels"]
        assert ROUTING_CONSTRAINTS_LABEL_KEY in persisted_labels
        parsed_persisted = parse_routing_constraints_label(persisted_labels)
        assert parsed_persisted is not None
        assert parsed_persisted.require_cross_vendor_review is True
        assert parsed_persisted.implementer_model == "claude-opus-5-5"


@pytest.mark.asyncio
async def test_sys_session_send_rejects_constraints_on_continuation_sends() -> None:
    spec = SimpleNamespace(
        sub_agents=[
            SimpleNamespace(
                name="claude_code",
                id="agent_claude",
                executor=SimpleNamespace(type="omnigent", config={"harness": "claude-native"}),
            ),
        ]
    )
    posted_events: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/events"):
            posted_events.append(str(request.url.path))
            return httpx.Response(202, json={"queued": True})
        if request.method == "GET" and request.url.path == "/v1/sessions/conv_parent":
            return httpx.Response(200, json={"agent_id": "agent_parent"})
        if request.method == "GET" and "child_sessions" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "conv_existing_idle",
                            "title": "claude_code:review-idle",
                            "busy": False,
                        },
                        {
                            "id": "conv_existing_busy",
                            "title": "claude_code:review-busy",
                            "busy": True,
                        },
                    ],
                    "has_more": False,
                },
            )
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://server"
    ) as client:
        # 1. By-ID continuation with routing_constraints -> rejected before posting event.
        err_by_id = await tool_dispatch._execute_subagent_tool(
            {
                "session_id": "conv_existing_idle",
                "args": {
                    "input": "Review diff",
                    "purpose": "review",
                    "routing_constraints": {"implementer_model": "claude-opus-5-5"},
                },
            },
            server_client=client,
            conversation_id="conv_parent",
            agent_spec=spec,  # type: ignore[arg-type]
            session_inbox=asyncio.Queue(),
        )
        assert "routing_constraints" in err_by_id
        assert "first created" in err_by_id
        assert posted_events == []

        # 2. Named existing idle child -> rejected before posting event.
        err_idle = await tool_dispatch._execute_subagent_tool(
            {
                "agent": "claude_code",
                "title": "review-idle",
                "args": {
                    "input": "Review diff",
                    "purpose": "review",
                    "routing_constraints": {"implementer_model": "claude-opus-5-5"},
                },
            },
            server_client=client,
            conversation_id="conv_parent",
            agent_spec=spec,  # type: ignore[arg-type]
            session_inbox=asyncio.Queue(),
        )
        assert "routing_constraints" in err_idle
        assert "first created" in err_idle
        assert posted_events == []

        # 3. Named existing in-flight/busy child -> rejected before steering into active turn.
        err_busy = await tool_dispatch._execute_subagent_tool(
            {
                "agent": "claude_code",
                "title": "review-busy",
                "args": {
                    "input": "Review diff",
                    "purpose": "review",
                    "routing_constraints": {"implementer_model": "claude-opus-5-5"},
                },
            },
            server_client=client,
            conversation_id="conv_parent",
            agent_spec=spec,  # type: ignore[arg-type]
            session_inbox=asyncio.Queue(),
        )
        assert "routing_constraints" in err_busy
        assert "first created" in err_busy
        assert posted_events == []


@pytest.mark.asyncio
async def test_native_hook_relay_serializes_constraints_and_fails_closed_on_outage(
    tmp_path: Any,
) -> None:
    from omnigent.runner.subagent_routing import (
        make_server_relay_resolver,
        start_subagent_router,
    )

    constraints = RoutingConstraints(
        purpose="review",
        require_cross_vendor_review=True,
        implementer_model="claude-opus-5-5",
    )
    req = SubagentRouteRequest(
        harness="claude-native",
        task_name="reviewer",
        prompt="review diff",
        parent_model="claude-sonnet-5",
        constraints=constraints,
    )

    # 1. Relay serializes routing_constraints to the server.
    captured_bodies: list[dict[str, Any]] = []

    def ok_handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "action": "redirect",
                "harness": "codex-native",
                "model": "gpt-6-astra",
                "rationale": "ok",
            },
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(ok_handler), base_url="http://server"
    ) as ok_client:
        resolver = make_server_relay_resolver(ok_client)
        decision = await resolver("conv_1", req)

    assert len(captured_bodies) == 1
    assert captured_bodies[0]["routing_constraints"]["require_cross_vendor_review"] is True
    assert captured_bodies[0]["routing_constraints"]["implementer_model"] == "claude-opus-5-5"
    assert decision.action == "redirect"

    # 2. Server-hop transport failure enforces constraints and denies same-vendor fallback.
    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(failing_handler), base_url="http://server"
    ) as bad_client:
        bad_resolver = make_server_relay_resolver(bad_client)
        outage_decision = await bad_resolver("conv_1", req)

    assert outage_decision.action == "deny"
    assert "reviewer_independence" in outage_decision.rationale

    # 3. Outer loopback endpoint exception/timeout path also denies violating spawns.
    async def crashing_resolver(session_id: str, route_req: SubagentRouteRequest) -> Any:
        raise RuntimeError("boom")

    loop = asyncio.get_running_loop()
    router = start_subagent_router(
        bridge_dir=tmp_path,
        session_id="conv_1",
        resolver=crashing_resolver,
        loop=loop,
        request_timeout_s=1.0,
    )
    try:
        async with httpx.AsyncClient() as http_client:
            resp = await http_client.post(
                f"{router.url}/v1/sessions/conv_1/route-subagent",
                headers={"Authorization": f"Bearer {router.token}"},
                json={
                    "harness": "claude-native",
                    "parent_model": "claude-sonnet-5",
                    "purpose": "review",
                    "routing_constraints": {"implementer_model": "claude-opus-5-5"},
                },
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["action"] == "deny"
        assert "reviewer_independence" in body["rationale"]
    finally:
        router.close()
