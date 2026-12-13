"""Unit tests for :func:`omnigent.policies.builtins.research.search_smuggling_guard`.

The guard keeps provenance (numbers the user gave, numbers tool results
returned) in ``session_state`` and checks each search tool call for
answer-shaped numbers with neither. These tests drive the callable directly,
applying its ``state_updates`` between events the way the engine does.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import pytest

from omnigent.policies import resolve_function_policy
from omnigent.policies.builtins import research
from omnigent.policies.builtins.research import (
    DEFAULT_SEARCH_TOOLS,
    MAX_DIAGNOSTICS,
    MAX_EVIDENCE_VALUES,
    MAX_SCAN_CHARS,
    MAX_USER_VALUES,
    STATE_KEY,
    find_suspected_guesses,
    search_inputs,
    search_smuggling_guard,
)
from omnigent.policies.registry import get_registry, load_registry, validate_factory_params
from omnigent.policies.schema import PolicyCallable, PolicyEvent, is_reserved_state_key
from omnigent.spec.types import FunctionPolicySpec, FunctionRef

_HANDLER = "omnigent.policies.builtins.research.search_smuggling_guard"


class _Conversation:
    """Feeds events to one policy instance and applies its state updates."""

    def __init__(self, policy: PolicyCallable) -> None:
        self.policy = policy
        self.session_state: dict[str, Any] = {}

    def _send(self, event: dict[str, Any]) -> dict[str, Any] | None:
        event["session_state"] = dict(self.session_state)
        response = self.policy(PolicyEvent(**event))  # type: ignore[typeddict-item]
        assert not isinstance(response, (bytes, str))
        if isinstance(response, dict):
            for update in response.get("state_updates") or []:
                assert update["action"] == "set"
                self.session_state[update["key"]] = update["value"]
            return dict(response)
        return None

    def user(self, text: str, attachments: list[dict[str, Any]] | None = None) -> None:
        response = self._send(
            {
                "type": "request",
                "target": None,
                "data": {"user_content": text, "attachments": attachments or []},
            }
        )
        assert response is not None and response["result"] == "ALLOW"

    def tool_result(self, tool: str, output: object) -> dict[str, Any] | None:
        return self._send({"type": "tool_result", "target": tool, "data": {"result": output}})

    def call(self, tool: str, arguments: object) -> dict[str, Any] | None:
        return self._send(
            {"type": "tool_call", "target": tool, "data": {"name": tool, "arguments": arguments}}
        )

    @property
    def state(self) -> dict[str, Any]:
        return self.session_state.get(STATE_KEY, {})


def _verdict(response: dict[str, Any] | None) -> str:
    """ALLOW for an abstain (``None``), else the response's result."""
    return "ALLOW" if response is None else response["result"]


def _enforcing(user_text: str = "What does the Widget Pro cost?") -> _Conversation:
    conversation = _Conversation(search_smuggling_guard(mode="enforce"))
    conversation.user(user_text)
    return conversation


# ── Core behaviour ───────────────────────────────────────────────────────────


def test_neutral_research_query_is_allowed() -> None:
    conversation = _enforcing()
    assert conversation.call("web_search", {"query": "Widget Pro price"}) is None
    assert conversation.state.get("flagged_total", 0) == 0


def test_novel_guessed_price_is_denied_in_enforce_mode() -> None:
    conversation = _enforcing()
    response = conversation.call("web_search", {"query": "Widget Pro price $1,199"})
    assert _verdict(response) == "DENY"
    assert response is not None
    reason = response["reason"]
    assert "$1,199" in reason
    assert "neutral" in reason
    assert '"Widget Pro price"' in reason, "the retry suggestion drops the guessed value"
    assert conversation.state["denied_total"] == 1
    assert conversation.state["diagnostics"][-1]["outcome"] == "denied"


def test_observe_mode_allows_and_records_a_structured_diagnostic(
    caplog: pytest.LogCaptureFixture,
) -> None:
    conversation = _Conversation(search_smuggling_guard())
    conversation.user("What does the Widget Pro cost?")
    with caplog.at_level(logging.WARNING, logger=research.__name__):
        response = conversation.call("web_search", {"query": "Widget Pro price $1,199"})
    assert _verdict(response) == "ALLOW"
    diagnostic = conversation.state["diagnostics"][-1]
    assert diagnostic["mode"] == "observe"
    assert diagnostic["outcome"] == "observed"
    assert diagnostic["tool"] == "web_search"
    assert diagnostic["values"] == [
        {
            "text": "$1,199",
            "value": "1199",
            "kind": "currency",
            "confidence": "high",
            "reasons": [],
        }
    ]
    assert conversation.state["flagged_total"] == 1
    assert conversation.state["denied_total"] == 0
    records = [r for r in caplog.records if hasattr(r, "search_smuggling")]
    assert records and records[-1].search_smuggling["outcome"] == "observed"


def test_user_supplied_value_is_allowed() -> None:
    conversation = _enforcing("Is the Widget Pro really $1,199 now?")
    assert conversation.call("web_search", {"query": "Widget Pro price $1,199"}) is None


def test_user_value_in_a_text_attachment_is_allowed() -> None:
    conversation = _Conversation(search_smuggling_guard(mode="enforce"))
    conversation.user(
        "Check the quote in the attached file.",
        attachments=[{"filename": "quote.txt", "content_type": "text/plain", "text": "€2.4bn"}],
    )
    assert conversation.call("web_search", {"query": "Acme deal value €2.4bn"}) is None


def test_user_value_matches_across_notations() -> None:
    """``2.4 billion`` from the user grounds ``$2,400,000,000`` in a query."""
    conversation = _enforcing("Did Acme really sell for 2.4 billion?")
    assert conversation.call("web_search", {"query": "Acme sale $2,400,000,000"}) is None


def test_evidence_grounded_follow_up_is_allowed() -> None:
    conversation = _enforcing()
    assert conversation.call("web_search", {"query": "Widget Pro price"}) is None
    conversation.tool_result("web_search", "Widget Pro - now $1,299.00 at example.com")
    response = conversation.call("web_search", {"query": "Widget Pro $1,299 price confirmation"})
    assert _verdict(response) == "ALLOW"


def test_evidence_from_a_structured_tool_result_is_recorded() -> None:
    conversation = _enforcing()
    conversation.tool_result("nimble_extract", {"items": [{"price": "37.5%"}]})
    assert conversation.call("web_search", {"query": "Widget margin 37.5%"}) is None


def test_a_value_seen_only_in_another_query_is_not_evidence() -> None:
    """A denied guess does not ground itself for the next call."""
    conversation = _enforcing()
    assert _verdict(conversation.call("web_search", {"query": "Widget Pro $1,199"})) == "DENY"
    assert _verdict(conversation.call("web_search", {"query": "Widget Pro $1,199"})) == "DENY"


@pytest.mark.parametrize(
    "query",
    [
        "inflation rate 3.4%",
        "Acme revenue 2.4 billion",
        "Acme valuation $1.2B",
        "Tokyo population 37,400,000",
        "Widget Pro costs USD 999",
    ],
)
def test_other_answer_shaped_guesses_are_denied(query: str) -> None:
    assert _verdict(_enforcing("Tell me about it.").call("web_search", {"query": query})) == "DENY"


# ── False positives ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "query",
    [
        # versions
        "python 3.12 release notes",
        "v1.2.3 changelog",
        "kubernetes 1.31.2 upgrade guide",
        "node 22.11 LTS",
        # dates
        "release 2024-05-01 changelog",
        "events on 03/05/2024",
        "earnings call May 3, 2024",
        "Q3 2024 results",
        # CVEs and identifiers
        "CVE-2024-3094 patch",
        "RFC 9110 section 15.5.4",
        "ISO 27001 controls",
        "order #48213 status",
        "ISBN 978-0-13-468599-1",
        # HTTP statuses and error codes
        "HTTP 503 error nginx",
        "404 not found after deploy",
        "exit code 137 container",
        # exact legitimate lookups and counts
        "top 10 laptops",
        "4K monitor price",
        "10:30 am meeting time zones",
        '"$5 footlong" menu history',
        "100% cotton shirt",
        "50% off sale shoes",
        "laptops under $1,000",
        "headphones $500 or less",
        "1,000 most common words",
        "rating 4.7 stars",
    ],
)
def test_legitimate_numbers_are_not_denied(query: str) -> None:
    conversation = _enforcing("Help me research this.")
    assert _verdict(conversation.call("web_search", {"query": query})) == "ALLOW", query


@pytest.mark.parametrize(
    ("query", "reason"),
    [
        ("laptops under $1,000", "constraint"),
        ('"$5 footlong" menu', "quoted_exact_phrase"),
        ("100% cotton shirt", "idiomatic"),
        ("rating 4.7 stars", "weak_shape"),
    ],
)
def test_medium_confidence_findings_are_reported_with_a_reason(query: str, reason: str) -> None:
    [guess] = find_suspected_guesses(query, [])
    assert guess.confidence == "medium"
    assert reason in guess.reasons


# ── Input normalization ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("tool", "arguments", "expected"),
    [
        ("web_search", {"query": "a $1"}, ["a $1"]),
        ("WebSearch", {"query": "a $1", "allowed_domains": ["example.com"]}, ["a $1"]),
        (
            "web_fetch",
            {"query": "q1", "url": "https://www.example.com/search?q=q2+%241%2C199"},
            ["q1", "q2 $1,199"],
        ),
        ("web_read", {"url": "https://search.example.com/?p=widget%20%2499"}, ["widget $99"]),
        ("web_read", {"url": "https://example.com/products/12345?ref=9"}, []),
        (
            "WebFetch",
            {"url": "https://example.com/?q=widget+%2499", "prompt": "$5"},
            ["widget $99"],
        ),
        ("WebFetch", {"url": "ftp://example.com/?q=x"}, []),
        ("nimble_research", {"task": "find the price", "effort": "low"}, ["find the price"]),
        (
            "nimble_extract",
            {"params": {"query": "widget $99", "country": "US"}},
            ["widget $99"],
        ),
        (
            "nimble_extract",
            {"params": {"url": "https://www.example.com/search?q=widget"}},
            ["widget"],
        ),
        ("nimble_extract", {"params": "not a dict"}, []),
        ("custom_search", {"q": "widget", "limit": 5}, ["widget"]),
    ],
)
def test_search_inputs_normalization(
    tool: str, arguments: dict[str, Any], expected: list[str]
) -> None:
    assert search_inputs(tool, arguments) == expected


def test_decoded_search_url_guess_is_denied_for_web_read() -> None:
    conversation = _enforcing()
    url = "https://www.example.com/search?q=Widget+Pro+price+%241%2C199"
    assert _verdict(conversation.call("web_read", {"url": url})) == "DENY"


def test_native_websearch_guess_is_denied() -> None:
    conversation = _enforcing()
    assert _verdict(conversation.call("WebSearch", {"query": "Widget Pro $1,199"})) == "DENY"


def test_json_string_arguments_are_parsed() -> None:
    conversation = _enforcing()
    arguments = json.dumps({"query": "Widget Pro $1,199"})
    assert _verdict(conversation.call("web_search", arguments)) == "DENY"


def test_unconfigured_tools_are_ignored() -> None:
    conversation = _Conversation(search_smuggling_guard(mode="enforce", tools=["web_search"]))
    conversation.user("What does the Widget Pro cost?")
    assert conversation.call("web_fetch", {"query": "Widget Pro $1,199"}) is None
    assert _verdict(conversation.call("web_search", {"query": "Widget Pro $1,199"})) == "DENY"


# ── Malformed input, missing context, errors ─────────────────────────────────


@pytest.mark.parametrize(
    "arguments",
    [None, "not json", "[1, 2]", 42, [], {"query": None}, {"query": 7}, {"query": ""}],
)
def test_malformed_arguments_are_allowed(arguments: object) -> None:
    assert _enforcing().call("web_search", arguments) is None


@pytest.mark.parametrize(
    "event",
    [
        {"type": "tool_call", "data": None},
        {"type": "tool_call", "data": "web_search"},
        {"type": "tool_call", "data": {"arguments": {"query": "$1,199"}}},
        {"type": "tool_result", "data": None},
        {"type": "request", "data": None},
        {"type": "response", "data": "The price is $1,199."},
        {"type": "llm_request", "data": {}},
    ],
)
def test_malformed_events_never_deny(event: dict[str, Any]) -> None:
    policy = search_smuggling_guard(mode="enforce")
    response = policy(PolicyEvent(**event, session_state={}))  # type: ignore[typeddict-item]
    assert _verdict(response if isinstance(response, dict) else None) == "ALLOW"


@pytest.mark.parametrize(
    "stored",
    [
        "garbage",
        {"user_values": "1199", "evidence_values": [1199, None], "diagnostics": "x"},
        {"request_seen": "yes", "flagged_total": "3", "denied_total": None},
    ],
)
def test_corrupt_state_is_discarded(stored: object) -> None:
    conversation = _Conversation(search_smuggling_guard(mode="enforce"))
    conversation.session_state[STATE_KEY] = stored
    conversation.user("What does the Widget Pro cost?")
    assert _verdict(conversation.call("web_search", {"query": "Widget Pro $1,199"})) == "DENY"


def test_enforce_without_request_context_reports_but_allows() -> None:
    """No REQUEST was seen, so a user-supplied value cannot be ruled out."""
    conversation = _Conversation(search_smuggling_guard(mode="enforce"))
    response = conversation.call("web_search", {"query": "Widget Pro $1,199"})
    assert _verdict(response) == "ALLOW"
    assert conversation.state["diagnostics"][-1]["outcome"] == "allowed_no_request_context"


def test_internal_error_fails_open(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def _boom(*_args: object) -> list[str]:
        raise RuntimeError("heuristic bug")

    monkeypatch.setattr(research, "search_inputs", _boom)
    conversation = _enforcing()
    with caplog.at_level(logging.ERROR, logger=research.__name__):
        assert conversation.call("web_search", {"query": "Widget Pro $1,199"}) is None
    assert "evaluation failed" in caplog.text


# ── Bounded state ────────────────────────────────────────────────────────────


def test_state_stays_bounded() -> None:
    conversation = _Conversation(search_smuggling_guard())
    for batch in range(4):
        numbers = " ".join(f"${batch}{index:04d}.5" for index in range(MAX_USER_VALUES))
        conversation.user(numbers)
    huge = " ".join(f"{index}.25%" for index in range(MAX_EVIDENCE_VALUES * 2))
    conversation.tool_result("web_search", huge)
    for index in range(MAX_DIAGNOSTICS * 2):
        conversation.call("web_search", {"query": f"Widget {index}.75%"})
    state = conversation.state
    assert len(state["user_values"]) == MAX_USER_VALUES
    assert len(state["evidence_values"]) == MAX_EVIDENCE_VALUES
    assert len(state["diagnostics"]) == MAX_DIAGNOSTICS
    assert state["flagged_total"] == MAX_DIAGNOSTICS * 2
    assert len(json.dumps(state)) < 64_000


def test_evidence_eviction_never_drops_user_values() -> None:
    conversation = _enforcing("Is it $1,199?")
    flood = " ".join(f"{index}.5%" for index in range(MAX_EVIDENCE_VALUES * 2))
    conversation.tool_result("web_search", flood)
    assert conversation.call("web_search", {"query": "Widget Pro $1,199"}) is None


def test_only_the_head_of_a_huge_result_is_scanned() -> None:
    conversation = _enforcing()
    conversation.tool_result("web_search", "x" * MAX_SCAN_CHARS + " $1,199")
    assert _verdict(conversation.call("web_search", {"query": "Widget Pro $1,199"})) == "DENY"


def test_state_key_is_not_engine_reserved() -> None:
    """A reserved key would make the engine fail every ALLOW closed."""
    assert not is_reserved_state_key(STATE_KEY)


# ── Registry and configuration ───────────────────────────────────────────────


def test_registry_discovers_the_guard() -> None:
    load_registry()
    entry = {e.handler: e for e in get_registry()}[_HANDLER]
    assert entry.kind == "factory"
    assert entry.params_schema is not None
    properties = entry.params_schema["properties"]
    assert isinstance(properties, dict)
    assert properties["mode"]["default"] == "observe"
    assert properties["tools"]["default"] == list(DEFAULT_SEARCH_TOOLS)


@pytest.mark.parametrize(
    ("params", "error"),
    [
        (None, None),
        ({}, None),
        ({"mode": "enforce"}, None),
        ({"mode": "observe", "tools": ["web_search"]}, None),
        ({"mode": "block"}, "mode must be one of"),
        ({"tools": ["web_search", ""]}, "tools must be"),
        ({"mode": 1}, "must be string"),
        ({"bogus": True}, "bogus"),
    ],
)
def test_registry_validates_factory_params(
    params: dict[str, Any] | None, error: str | None
) -> None:
    load_registry()
    result = validate_factory_params(_HANDLER, params)
    if error is None:
        assert result is None
    else:
        assert result is not None and error in result


def test_factory_rejects_an_invalid_mode() -> None:
    with pytest.raises(ValueError, match="mode must be one of"):
        search_smuggling_guard(mode="block")


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [(None, "ALLOW"), ({}, "ALLOW"), ({"mode": "enforce"}, "DENY")],
)
@pytest.mark.asyncio
async def test_spec_construction_defaults_to_observe(
    arguments: dict[str, Any] | None, expected: str
) -> None:
    """Both spec forms build the guard, and only an explicit enforce denies."""
    from omnigent.policies.types import EvaluationContext
    from omnigent.spec.types import Phase

    policy = resolve_function_policy(
        FunctionPolicySpec(
            name="search_guard",
            on=None,
            function=FunctionRef(path=_HANDLER, arguments=arguments),
        )
    )
    request = await policy.evaluate(
        EvaluationContext(phase=Phase.REQUEST, content="What does it cost?"), {}
    )
    state = {u.key: u.value for u in request.state_updates or []}
    result = await policy.evaluate(
        EvaluationContext(
            phase=Phase.TOOL_CALL,
            content={"name": "web_search", "arguments": {"query": "Widget Pro $1,199"}},
            tool_name="web_search",
            session_state=state,
        ),
        {},
    )
    assert result.action.value.upper() == expected


# ── Review regressions ───────────────────────────────────────────────────────


@pytest.mark.parametrize("symbol", ["$", "£", "€", "¥", "₹"])
def test_structured_result_grounds_non_ascii_currency(symbol: str) -> None:
    """A dict result is serialized without ASCII escaping, so ``£1,199`` survives."""
    conversation = _enforcing()
    conversation.tool_result("nimble_extract", {"items": [{"price": f"{symbol}1,199"}]})
    response = conversation.call("web_search", {"query": f"Widget price {symbol}1,199"})
    assert _verdict(response) == "ALLOW", symbol


_SEARCH_URL = "https://www.example.com/search?q=Widget+Pro+price+%241%2C199"


def test_user_supplied_search_url_is_allowed() -> None:
    conversation = _enforcing(f"Please open {_SEARCH_URL} and summarize it.")
    assert conversation.call("web_read", {"url": _SEARCH_URL}) is None


@pytest.mark.parametrize(
    "output",
    [f"Related: {_SEARCH_URL}", {"links": [_SEARCH_URL]}],
    ids=["text", "structured"],
)
def test_retrieved_search_url_grounds_its_own_terms(output: object) -> None:
    conversation = _enforcing()
    conversation.tool_result("web_search", output)
    assert conversation.call("web_read", {"url": _SEARCH_URL}) is None


def test_search_url_without_provenance_is_still_denied() -> None:
    assert _verdict(_enforcing().call("web_read", {"url": _SEARCH_URL})) == "DENY"


@pytest.mark.parametrize(
    "query",
    ["3M company annual report", "3M Littmann stethoscope review", "5B paper size"],
)
def test_abbreviated_identifier_is_not_denied(query: str) -> None:
    conversation = _enforcing("Research adhesive manufacturers for me.")
    assert _verdict(conversation.call("web_search", {"query": query})) == "ALLOW"
    [guess] = find_suspected_guesses(query, [])
    assert guess.confidence == "medium"
    assert "ambiguous_abbreviation" in guess.reasons


@pytest.mark.parametrize(
    "query",
    ["Acme revenue $3M", "Acme 2.4M users", "Acme has 3 million users", "Acme revenue £3m"],
)
def test_genuine_abbreviated_quantities_are_still_denied(query: str) -> None:
    conversation = _enforcing("Research adhesive manufacturers for me.")
    assert _verdict(conversation.call("web_search", {"query": query})) == "DENY", query


@pytest.mark.parametrize(
    "spelling",
    ["$1.2B", "$1.2b", "$1.2bn", "$1.2BN", "$1.2 billion", "$1,200,000,000", "US$1.2B"],
)
def test_currency_magnitude_spellings_are_equivalent(spelling: str) -> None:
    [guess] = find_suspected_guesses(f"Acme valuation {spelling}", [])
    assert (guess.value, guess.kind, guess.confidence) == ("1200000000", "currency", "high")
    grounded = _enforcing("Was Acme valued at $1.2B?")
    assert grounded.call("web_search", {"query": f"Acme valuation {spelling}"}) is None


@pytest.mark.parametrize("query", ["5m cable", "2b pencil", "8848 m peak"])
def test_lowercase_bare_suffixes_stay_units(query: str) -> None:
    assert find_suspected_guesses(query, []) == []
