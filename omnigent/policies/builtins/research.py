"""Built-in research-integrity policies.

``search_smuggling_guard`` watches for *search smuggling*: an agent guesses an
answer, then puts that unsupported guess into its search queries, so the
evidence it gathers is sampled around its own guess rather than around the
question. A query such as ``"Widget Pro price $1,199"`` asks the web to
confirm a number the agent made up; ``"Widget Pro price"`` asks it a question.

This first phase covers one shape of guess only: answer-shaped NUMERIC values
(currency amounts, percentages, magnitudes such as ``2.4 billion``,
thousands-grouped numbers and bare decimals) that appear in a search input but
in neither the user's request nor any tool result seen so far in the
conversation. Entity and title guesses are out of scope.

The heuristic is deterministic and local (regular expressions over the
explicit search inputs). It calls no classifier or external service. It is a
research-quality guard, not a security boundary: it sees only the explicit
search inputs of the tools it knows, and fails open when it cannot evaluate.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Literal
from urllib.parse import parse_qsl, urlsplit

from omnigent.policies.schema import (
    PolicyCallable,
    PolicyEvent,
    PolicyResponse,
    StateUpdateEntry,
    request_attachments,
    request_user_text,
)

_log = logging.getLogger(__name__)

_GuardMode = Literal["observe", "enforce"]
_MODES: frozenset[str] = frozenset({"observe", "enforce"})

# The explicit search tools this guard reads by default. Omnigent built-ins use
# snake_case; ``WebSearch`` / ``WebFetch`` are the Claude Code native tools that
# reach TOOL_CALL through the PreToolUse hook.
DEFAULT_SEARCH_TOOLS: tuple[str, ...] = (
    "web_search",
    "web_fetch",
    "web_read",
    "nimble_research",
    "nimble_extract",
    "WebSearch",
    "WebFetch",
)

# One session_state key holds the whole guard state. Deliberately NOT under the
# engine-reserved ``_policy_`` prefix, which only an approved ASK may write.
STATE_KEY = "_search_smuggling_guard"
_STATE_VERSION = 1

# Bounds. The state is persisted with the conversation on every write, so every
# list in it is capped. User values are kept apart from evidence so a large tool
# result can never evict what the user said.
MAX_USER_VALUES = 256
MAX_EVIDENCE_VALUES = 1024
MAX_DIAGNOSTICS = 20
# Only the head of very large texts is scanned, to bound CPU per event.
MAX_SCAN_CHARS = 200_000
# Search inputs longer than this are truncated before scanning.
MAX_QUERY_CHARS = 4_000
# Query text kept in a diagnostic record.
_DIAGNOSTIC_QUERY_CHARS = 200
# At most this many search inputs are read from one tool call.
_MAX_SEARCH_INPUTS = 16

# Query-string parameters that carry the search terms of a search-results URL
# (Google ``q``, Bing ``q``, Yahoo ``p``, Baidu ``wd``, Yandex ``text``, ...).
_SEARCH_URL_PARAMS: frozenset[str] = frozenset(
    {"q", "query", "p", "wd", "text", "search", "search_query", "keywords", "k", "term"}
)
# Keys whose string values are search terms in a generic arguments object
# (``nimble_extract`` template params, or tools added through ``tools``).
_QUERY_KEYS: frozenset[str] = frozenset(
    {"query", "q", "search", "search_query", "keyword", "keywords", "term", "task"}
)
_URL_KEYS: frozenset[str] = frozenset({"url", "start_url", "source_url"})
# URLs embedded in free text (user messages, tool results).
_URL_RE = re.compile(r"https?://[^\s\"'<>()\[\]{}]+", re.IGNORECASE)

Confidence = Literal["high", "medium"]
_Kind = Literal["currency", "percent", "magnitude", "grouped", "decimal", "integer"]
# Kinds a guess can take with high confidence. Bare decimals are too often
# versions, ratings or measurements to deny on.
_HIGH_CONFIDENCE_KINDS: frozenset[str] = frozenset({"currency", "percent", "magnitude", "grouped"})
# A thousands-grouped number below this is too often a count ("1,000 most
# common words") to deny on; a guessed population or total is usually larger.
_HIGH_CONFIDENCE_GROUPED_MIN = Decimal(1_000_000)
# ``0%`` and ``100%`` are idioms ("100% cotton") far more often than answers.
_IDIOMATIC_PERCENTS: frozenset[str] = frozenset({"0", "100"})
# Text right after a value that makes it a constraint ("50% off").
_CONSTRAINT_AFTER_RE = re.compile(r"^\s*(?:off|or\s+(?:less|more|under|over|below|above))\b", re.I)

_MAGNITUDES: dict[str, Decimal] = {
    "k": Decimal(10) ** 3,
    "thousand": Decimal(10) ** 3,
    "m": Decimal(10) ** 6,
    "mn": Decimal(10) ** 6,
    "million": Decimal(10) ** 6,
    "b": Decimal(10) ** 9,
    "bn": Decimal(10) ** 9,
    "billion": Decimal(10) ** 9,
    "tn": Decimal(10) ** 12,
    "trillion": Decimal(10) ** 12,
}

_NUMBER_RE = re.compile(
    r"""
    (?P<prefix>US\$|[$€£¥₹]|\b(?:USD|EUR|GBP|JPY|INR|CAD|AUD)\s?)?
    (?P<number>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)
    (?P<suffix>
        \s?%
      | \s?(?:percent|per\s?cent)\b
      | \s?(?:thousand|million|billion|trillion)\b
      | (?i:k|m|mn|b|bn|tn)\b
      | \s?(?:USD|EUR|GBP|JPY|INR|CAD|AUD|dollars?|euros?|pounds?)\b
    )?
    """,
    re.VERBOSE,
)

# A number glued to these characters is part of an identifier, version, date,
# time, path or CVE (``v1.2``, ``1.2.3``, ``2024-05-01``, ``CVE-2024-3094``,
# ``10:30``, ``gpt-4``, ``item_12``), never a free-standing quantity.
_GLUE_BEFORE = frozenset("-/:._#@\\")
# Abbreviated magnitude suffixes accepted WITHOUT a currency marker. Lowercase
# ``m`` / ``b`` alone are metres / bytes as often as millions / billions, so
# they count only after an explicit currency (``$1.2b``, ``£5m``), where any
# letter case is accepted.
_BARE_ABBREVIATED_SUFFIXES = frozenset({"k", "K", "M", "mn", "B", "bn", "tn"})
_ABBREVIATED_SUFFIXES = frozenset({"k", "m", "mn", "b", "bn", "tn"})
_GLUE_AFTER = frozenset("-/:._@\\")

# Words that make a following number a version / protocol / identifier.
_IDENTIFIER_CONTEXT_RE = re.compile(
    r"(?:\b(?:version|ver|release|v|python|node(?:js)?|java|golang|go|rust|ruby|php|perl|"
    r"kernel|linux|ubuntu|debian|fedora|ios|ipados|android|macos|windows|chrome|firefox|"
    r"api|sdk|spec|protocol|tls|ssl|http|ipv|rfc|iso|cve|status|error|code|port|issue|"
    r"ticket|build|model|part|sku|isbn|section|chapter|form|no|number|id)\s*)$",
    re.IGNORECASE,
)

# Phrases that turn a value into a search constraint (``laptops under $1,000``)
# rather than an asserted answer. A guess phrased as a constraint is still
# reported, but only with medium confidence, so enforce mode never denies it.
_CONSTRAINT_CONTEXT_RE = re.compile(
    r"(?:\b(?:under|below|over|above|less\s+than|more\s+than|fewer\s+than|greater\s+than|"
    r"cheaper\s+than|at\s+least|at\s+most|up\s+to|between|within|budget|max(?:imum)?|"
    r"min(?:imum)?|no\s+more\s+than)\b|[<>≤≥])[^.;!?]{0,24}$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NumericMention:
    """One number found in a text.

    :param text: The matched text, e.g. ``"$1,199"``.
    :param value: Canonical value string, e.g. ``"1199"`` or ``"2400000000"``.
    :param kind: Shape of the number, e.g. ``"currency"``.
    :param start: Offset of the match in the scanned text.
    :param end: Offset just past the match in the scanned text.
    :param abbreviated: Whether a whole number carries a one- to two-letter
        magnitude suffix and no currency, e.g. ``3M`` -- as often a name
        (``3M``, the company) as an amount.
    """

    text: str
    value: str
    kind: _Kind
    start: int
    end: int
    abbreviated: bool = False


@dataclass(frozen=True)
class SuspectedGuess:
    """A numeric value in a search input with no provenance.

    :param text: The matched text, e.g. ``"$1,199"``.
    :param value: Canonical value string, e.g. ``"1199"``.
    :param kind: Shape of the number, e.g. ``"currency"``.
    :param confidence: ``"high"`` (enforce mode denies) or ``"medium"``
        (reported only).
    :param reasons: Why the confidence was lowered, e.g. ``["constraint"]``.
    """

    text: str
    value: str
    kind: str
    confidence: Confidence
    reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        """Return the JSON-serializable diagnostic form."""
        return {
            "text": self.text,
            "value": self.value,
            "kind": self.kind,
            "confidence": self.confidence,
            "reasons": list(self.reasons),
        }


# ── Number extraction ──────────────────────────────────────────────────────


def _canonical_value(number: str, scale: Decimal) -> str | None:
    """Return a canonical decimal string for *number* × *scale*."""
    try:
        value = Decimal(number.replace(",", "")) * scale
    except InvalidOperation:
        return None
    normalized = value.normalize()
    # ``normalize`` turns 1200 into 1.2E+3; render it back in plain notation.
    return format(normalized, "f")


def _is_glued(text: str, match: re.Match[str]) -> bool:
    """Return whether the number is glued to an identifier, version or date."""
    has_prefix = bool(match.group("prefix"))
    start = match.start("number") if not has_prefix else match.start()
    end = match.end()
    before = text[start - 1] if start > 0 else ""
    after = text[end] if end < len(text) else ""
    after_next = text[end + 1] if end + 1 < len(text) else ""
    if not has_prefix and before and (before.isalnum() or before in _GLUE_BEFORE):
        return True
    if after.isalnum():
        return True
    # A trailing separator followed by more digits/letters continues an
    # identifier (``1.2.3``, ``2024-05``); followed by a space it is punctuation.
    return bool(after in _GLUE_AFTER and after_next and after_next.isalnum())


def _classify(match: re.Match[str]) -> tuple[_Kind, Decimal]:
    """Return the kind and scale of a numeric match."""
    prefix = (match.group("prefix") or "").strip()
    suffix = (match.group("suffix") or "").strip().lower().replace(" ", "")
    number = match.group("number")
    if suffix in ("%", "percent"):
        return "percent", Decimal(1)
    scale = _MAGNITUDES.get(suffix, Decimal(1))
    if prefix or suffix in {
        "usd",
        "eur",
        "gbp",
        "jpy",
        "inr",
        "cad",
        "aud",
        "dollar",
        "dollars",
        "euro",
        "euros",
        "pound",
        "pounds",
    }:
        return "currency", scale
    if suffix == "k" and "." not in number and int(number) < 10:
        # ``4K`` / ``8K`` are display resolutions, not thousands.
        return "integer", Decimal(1)
    if suffix in _MAGNITUDES:
        return "magnitude", scale
    if "," in number:
        return "grouped", scale
    if "." in number:
        return "decimal", scale
    return "integer", scale


def extract_numbers(text: str) -> list[NumericMention]:
    """Return the free-standing numbers in *text*.

    Numbers glued to identifiers, versions, dates, times, paths and CVE ids
    (``v1.2``, ``1.2.3``, ``2024-05-01``, ``CVE-2024-3094``) are skipped.

    :param text: Text to scan; only the first :data:`MAX_SCAN_CHARS` are read.
    :returns: Mentions in order of appearance.
    """
    scanned = text[:MAX_SCAN_CHARS]
    mentions: list[NumericMention] = []
    for match in _NUMBER_RE.finditer(scanned):
        if _is_glued(scanned, match):
            continue
        suffix = match.group("suffix") or ""
        has_currency = bool(match.group("prefix"))
        is_abbreviation = suffix.lower() in _ABBREVIATED_SUFFIXES
        if is_abbreviation and not has_currency and suffix not in _BARE_ABBREVIATED_SUFFIXES:
            # ``5m`` / ``2b`` with no currency: unit or identifier, not a magnitude.
            continue
        kind, scale = _classify(match)
        value = _canonical_value(match.group("number"), scale)
        if value is None:
            continue
        mentions.append(
            NumericMention(
                text=match.group(0).strip(),
                value=value,
                kind=kind,
                start=match.start(),
                end=match.end(),
                abbreviated=(
                    is_abbreviation and not has_currency and "." not in match.group("number")
                ),
            )
        )
    return mentions


def _provenance_values(text: str) -> list[str]:
    """Return every canonical value a text can ground, including bare integers.

    A glued number is still evidence of itself: ``1.2.3`` in a changelog
    grounds a later ``1.2`` no less than ``1.2`` would, so this pass keeps the
    raw digit runs that :func:`extract_numbers` deliberately skips.
    """
    scanned = text[:MAX_SCAN_CHARS]
    texts = [scanned]
    # A search-results URL carries its terms percent-encoded; search inputs are
    # read decoded, so provenance must be too or an exact supplied or retrieved
    # search URL would be denied as its own guess.
    for url in _URL_RE.findall(scanned):
        texts.extend(_decoded_search_terms(url))
    values = [mention.value for part in texts for mention in extract_numbers(part)]
    for raw in re.findall(r"\d+(?:\.\d+)?", " ".join(texts)):
        canonical = _canonical_value(raw, Decimal(1))
        if canonical is not None:
            values.append(canonical)
    return values


# ── Search input normalization ─────────────────────────────────────────────


def _decoded_search_terms(url: str) -> list[str]:
    """Return the decoded search terms carried by a search-results URL.

    Only well-known search parameters are read (``q``, ``query``, ``p``, ...).
    Path segments and other parameters are page identifiers, not searches.

    :param url: Candidate URL, e.g. ``"https://www.example.com/search?q=x+y"``.
    :returns: The decoded terms; empty for a non-http(s) or non-search URL.
    """
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return []
    if parts.scheme.lower() not in ("http", "https") or not parts.query:
        return []
    return [
        value
        for key, value in parse_qsl(parts.query, keep_blank_values=False)
        if key.lower() in _SEARCH_URL_PARAMS and value.strip()
    ]


def _string(value: object) -> str | None:
    """Return *value* when it is a non-blank string."""
    return value if isinstance(value, str) and value.strip() else None


def _generic_inputs(arguments: Mapping[str, object]) -> list[str]:
    """Search inputs from a generic arguments object (one level deep)."""
    inputs: list[str] = []
    for key, value in arguments.items():
        text = _string(value)
        if text is None or not isinstance(key, str):
            continue
        lowered = key.lower()
        if lowered in _QUERY_KEYS:
            inputs.append(text)
        elif lowered in _URL_KEYS:
            inputs.extend(_decoded_search_terms(text))
    return inputs


def search_inputs(tool_name: str, arguments: Mapping[str, object]) -> list[str]:
    """Return the explicit search inputs of one tool call.

    - ``web_search`` / ``WebSearch``: ``query``.
    - ``web_fetch``: ``query``, plus the search terms of ``url`` when it is a
      search-results URL.
    - ``web_read`` / ``WebFetch``: the search terms of ``url`` (a plain page
      URL has none).
    - ``nimble_research``: ``task``.
    - ``nimble_extract``: the query-like and URL values of ``params``.
    - Any other configured tool: query-like and URL values of the arguments.

    :param tool_name: Tool name, e.g. ``"web_search"``.
    :param arguments: Parsed tool arguments.
    :returns: Search input strings, each truncated to
        :data:`MAX_QUERY_CHARS`; at most ``_MAX_SEARCH_INPUTS`` of them.
    """
    inputs: list[str] = []
    if tool_name in ("web_search", "WebSearch"):
        query = _string(arguments.get("query"))
        if query is not None:
            inputs.append(query)
    elif tool_name == "web_fetch":
        query = _string(arguments.get("query"))
        if query is not None:
            inputs.append(query)
        url = _string(arguments.get("url"))
        if url is not None:
            inputs.extend(_decoded_search_terms(url))
    elif tool_name in ("web_read", "WebFetch"):
        url = _string(arguments.get("url"))
        if url is not None:
            inputs.extend(_decoded_search_terms(url))
    elif tool_name == "nimble_research":
        task = _string(arguments.get("task"))
        if task is not None:
            inputs.append(task)
    elif tool_name == "nimble_extract":
        params = arguments.get("params")
        if isinstance(params, Mapping):
            inputs.extend(_generic_inputs(params))
    else:
        inputs.extend(_generic_inputs(arguments))
    return [text[:MAX_QUERY_CHARS] for text in inputs[:_MAX_SEARCH_INPUTS]]


def _parse_arguments(raw: object) -> Mapping[str, object] | None:
    """Return tool arguments as a mapping, or ``None`` when malformed."""
    if isinstance(raw, Mapping):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return None
        return parsed if isinstance(parsed, Mapping) else None
    return None


# ── Detection ──────────────────────────────────────────────────────────────


def _inside_quotes(text: str, offset: int) -> bool:
    """Return whether *offset* falls inside a double-quoted phrase."""
    return text.count('"', 0, offset) % 2 == 1


def find_suspected_guesses(query: str, known_values: Iterable[str]) -> list[SuspectedGuess]:
    """Return the answer-shaped numbers in *query* that have no provenance.

    A value has provenance when its canonical form appears in *known_values*
    (numbers from the user's request or retrieved evidence). Bare integers
    are never reported: they are counts, years, ports, HTTP statuses and ids
    far more often than guessed answers.

    :param query: One search input.
    :param known_values: Canonical values with provenance.
    :returns: Suspected guesses in order of appearance.
    """
    known = set(known_values)
    guesses: list[SuspectedGuess] = []
    for mention in extract_numbers(query):
        if mention.kind == "integer" or mention.value in known:
            continue
        before = query[: mention.start]
        if _IDENTIFIER_CONTEXT_RE.search(before[-24:]):
            continue
        reasons: list[str] = []
        if mention.kind not in _HIGH_CONFIDENCE_KINDS or (
            mention.kind == "grouped" and Decimal(mention.value) < _HIGH_CONFIDENCE_GROUPED_MIN
        ):
            reasons.append("weak_shape")
        if mention.abbreviated:
            reasons.append("ambiguous_abbreviation")
        if mention.kind == "percent" and mention.value in _IDIOMATIC_PERCENTS:
            reasons.append("idiomatic")
        if _CONSTRAINT_CONTEXT_RE.search(before[-40:]) or _CONSTRAINT_AFTER_RE.match(
            query[mention.end :]
        ):
            reasons.append("constraint")
        if _inside_quotes(query, mention.start):
            reasons.append("quoted_exact_phrase")
        guesses.append(
            SuspectedGuess(
                text=mention.text,
                value=mention.value,
                kind=mention.kind,
                confidence="medium" if reasons else "high",
                reasons=tuple(reasons),
            )
        )
    return guesses


def _neutral_rewrite(query: str, guesses: list[SuspectedGuess]) -> str:
    """Return *query* with the flagged values removed, as a retry suggestion."""
    rewritten = query
    for guess in guesses:
        rewritten = rewritten.replace(guess.text, " ")
    return re.sub(r"\s{2,}", " ", rewritten).strip(" ,;:-")


# ── State ──────────────────────────────────────────────────────────────────


def _string_list(value: object) -> list[str]:
    """Return the string items of a list, dropping anything else."""
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


@dataclass
class _GuardState:
    """The guard's per-conversation state, as kept in ``session_state``.

    :param request_seen: Whether a ``request`` event has been recorded.
    :param user_values: Canonical values from the user's messages.
    :param evidence_values: Canonical values from tool results.
    :param diagnostics: The most recent findings, newest last.
    :param flagged_total: Search calls with at least one finding.
    :param denied_total: Search calls denied in enforce mode.
    """

    request_seen: bool
    user_values: list[str]
    evidence_values: list[str]
    diagnostics: list[dict[str, object]]
    flagged_total: int
    denied_total: int

    @classmethod
    def load(cls, session_state: object) -> _GuardState:
        """Return a well-formed, bounded copy of the state in *session_state*.

        Anything malformed (a non-dict state, non-string values, a wrong
        type for a counter) is dropped rather than trusted.
        """
        raw = session_state.get(STATE_KEY) if isinstance(session_state, Mapping) else None
        stored = raw if isinstance(raw, Mapping) else {}
        diagnostics = stored.get("diagnostics")
        flagged = stored.get("flagged_total")
        denied = stored.get("denied_total")
        return cls(
            request_seen=stored.get("request_seen") is True,
            user_values=_string_list(stored.get("user_values"))[-MAX_USER_VALUES:],
            evidence_values=_string_list(stored.get("evidence_values"))[-MAX_EVIDENCE_VALUES:],
            diagnostics=(
                [dict(item) for item in diagnostics if isinstance(item, Mapping)][
                    -MAX_DIAGNOSTICS:
                ]
                if isinstance(diagnostics, list)
                else []
            ),
            flagged_total=flagged if isinstance(flagged, int) else 0,
            denied_total=denied if isinstance(denied, int) else 0,
        )

    def updates(self) -> list[StateUpdateEntry]:
        """Return the single state update that persists this state."""
        value: dict[str, object] = {
            "version": _STATE_VERSION,
            "request_seen": self.request_seen,
            "user_values": self.user_values,
            "evidence_values": self.evidence_values,
            "diagnostics": self.diagnostics,
            "flagged_total": self.flagged_total,
            "denied_total": self.denied_total,
        }
        return [{"key": STATE_KEY, "action": "set", "value": value}]


def _merge_values(existing: list[str], new: Iterable[str], cap: int) -> list[str]:
    """Append unseen *new* values, keeping the most recent *cap* entries."""
    # A dict keeps insertion order; popping and re-adding a value refreshes its
    # recency so a re-seen value survives eviction.
    merged = dict.fromkeys(existing)
    for value in new:
        merged.pop(value, None)
        merged[value] = None
    return list(merged)[-cap:]


# ── Policy ─────────────────────────────────────────────────────────────────


def _validate_params(params: dict[str, object]) -> str | None:
    """Registry ``params_validator``: check ``mode`` and ``tools`` values."""
    mode = params.get("mode")
    if mode is not None and (not isinstance(mode, str) or mode.lower() not in _MODES):
        return f"mode must be one of {sorted(_MODES)}, got {mode!r}"
    tools = params.get("tools")
    if tools is not None and (
        not isinstance(tools, list) or not all(isinstance(t, str) and t for t in tools)
    ):
        return "tools must be a list of non-empty tool names"
    return None


def search_smuggling_guard(
    mode: str = "observe",
    tools: list[str] | None = None,
) -> PolicyCallable:
    """Factory: flag (observe) or deny (enforce) guessed numbers in search queries.

    The policy self-selects its phases; declare it without ``on:`` so it sees
    all three it uses:

    - ``request``: records the numbers in the user's message and its text
      attachments (user provenance).
    - ``tool_result``: records the numbers in every tool result (evidence).
    - ``tool_call``: for a configured search tool, finds answer-shaped numbers
      in the explicit search inputs that have no user or evidence provenance.

    In ``observe`` mode (the default) every finding is logged and appended to
    a bounded diagnostics list in ``session_state["_search_smuggling_guard"]``,
    and the call is always allowed. In ``enforce`` mode a call carrying a
    high-confidence guess is denied with feedback telling the agent to retry
    with neutral terms; medium-confidence findings are only reported.

    Enforce mode needs user provenance: until a ``request`` event has been
    seen in the conversation, nothing can be told apart from a user-supplied
    value, so findings are reported but not denied.

    The guard fails open: malformed arguments, missing context, or an internal
    error never deny a call. It is a research-quality aid, not a security
    control, and does not cover provider-hosted search, shell HTTP, browser
    typing or opaque MCP wrappers (see ``docs/POLICIES.md``).

    :param mode: ``"observe"`` (default) or ``"enforce"``.
    :param tools: Tool names whose search inputs are checked. Defaults to
        :data:`DEFAULT_SEARCH_TOOLS`.
    :returns: A policy callable.
    :raises ValueError: When *mode* or *tools* is invalid.
    """
    error = _validate_params({"mode": mode, "tools": tools})
    if error is not None:
        raise ValueError(f"search_smuggling_guard: {error}")
    guard_mode: _GuardMode = "enforce" if mode.lower() == "enforce" else "observe"
    search_tools = frozenset(tools if tools is not None else DEFAULT_SEARCH_TOOLS)

    def _on_request(event: PolicyEvent, state: _GuardState) -> PolicyResponse:
        data = event.get("data")
        texts = [request_user_text(data)]
        texts.extend(
            attachment["text"]
            for attachment in request_attachments(data)
            if isinstance(attachment.get("text"), str)
        )
        values = [value for text in texts if text for value in _provenance_values(str(text))]
        state.user_values = _merge_values(state.user_values, values, MAX_USER_VALUES)
        state.request_seen = True
        return {"result": "ALLOW", "state_updates": state.updates()}

    def _on_tool_result(event: PolicyEvent, state: _GuardState) -> PolicyResponse | None:
        data = event.get("data")
        result = data.get("result") if isinstance(data, Mapping) else data
        if result is None:
            return None
        text = (
            result
            if isinstance(result, str)
            else json.dumps(result, default=str, ensure_ascii=False)
        )
        values = _provenance_values(text)
        if not values:
            return None
        state.evidence_values = _merge_values(state.evidence_values, values, MAX_EVIDENCE_VALUES)
        return {"result": "ALLOW", "state_updates": state.updates()}

    def _on_tool_call(event: PolicyEvent, state: _GuardState) -> PolicyResponse | None:
        data = event.get("data")
        if not isinstance(data, Mapping):
            return None
        tool_name = data.get("name") or event.get("target")
        if not isinstance(tool_name, str) or tool_name not in search_tools:
            return None
        arguments = _parse_arguments(data.get("arguments"))
        if arguments is None:
            _log.info(
                "search_smuggling_guard: malformed arguments for %s; allowing",
                tool_name,
                extra={"search_smuggling": {"tool": tool_name, "outcome": "malformed_arguments"}},
            )
            return None
        known = state.user_values + state.evidence_values
        findings: list[tuple[str, list[SuspectedGuess]]] = []
        for query in search_inputs(tool_name, arguments):
            guesses = find_suspected_guesses(query, known)
            if guesses:
                findings.append((query, guesses))
        if not findings:
            return None

        all_guesses = [guess for _, guesses in findings for guess in guesses]
        high = [guess for guess in all_guesses if guess.confidence == "high"]
        if guard_mode == "enforce" and high and state.request_seen:
            outcome = "denied"
        elif guard_mode == "enforce" and high:
            outcome = "allowed_no_request_context"
        else:
            outcome = "observed"
        diagnostic: dict[str, object] = {
            "tool": tool_name,
            "mode": guard_mode,
            "outcome": outcome,
            "query": findings[0][0][:_DIAGNOSTIC_QUERY_CHARS],
            "values": [guess.as_dict() for guess in all_guesses],
        }
        _log.warning(
            "search_smuggling_guard: %s %s call with unsupported numeric value(s) %s",
            outcome,
            tool_name,
            ", ".join(guess.text for guess in all_guesses),
            extra={"search_smuggling": diagnostic},
        )
        state.diagnostics = [*state.diagnostics, diagnostic][-MAX_DIAGNOSTICS:]
        state.flagged_total += 1
        if outcome != "denied":
            return {"result": "ALLOW", "state_updates": state.updates()}

        state.denied_total += 1
        query, guesses = next(
            (query, guesses)
            for query, guesses in findings
            if any(guess.confidence == "high" for guess in guesses)
        )
        flagged = ", ".join(guess.text for guess in high)
        suggestion = _neutral_rewrite(query, [g for g in guesses if g.confidence == "high"])
        reason = (
            f"Search query contains {flagged}, a value that appears in neither the "
            "user's request nor any evidence retrieved so far. Searching for a guessed "
            "answer biases results toward confirming it. Retry with neutral "
            "evidence-gathering terms"
            + (f', e.g. "{suggestion}"' if suggestion else "")
            + ", then take the value from the sources you retrieve. If the user gave "
            "this value, quote their request; if a source gave it, fetch that source first."
        )
        return {"result": "DENY", "reason": reason, "state_updates": state.updates()}

    def evaluate(event: PolicyEvent) -> PolicyResponse | None:
        """Route one policy event to its phase handler.

        :param event: Policy event dict.
        :returns: ALLOW with state updates, DENY (enforce mode, high
            confidence), or ``None`` (abstain).
        """
        event_type = event.get("type")
        if event_type not in ("request", "tool_call", "tool_result"):
            return None
        try:
            state = _GuardState.load(event.get("session_state"))
            if event_type == "request":
                return _on_request(event, state)
            if event_type == "tool_result":
                return _on_tool_result(event, state)
            return _on_tool_call(event, state)
        except Exception:  # noqa: BLE001 - fail open, see below
            # Fail open: the engine turns a raised exception into a DENY, and a
            # bug in a research-quality heuristic must not block research.
            _log.exception("search_smuggling_guard: evaluation failed on %s; allowing", event_type)
            return None

    return evaluate


POLICY_REGISTRY: list[dict[str, object]] = [
    {
        "handler": "omnigent.policies.builtins.research.search_smuggling_guard",
        "kind": "factory",
        "name": "Search Smuggling Guard",
        "description": (
            "Flags search queries that carry a guessed numeric answer (a price, "
            "percentage or large figure found in neither the user's request nor any "
            "retrieved evidence), which biases the evidence toward the guess. "
            "observe (default) logs and records findings and always allows; enforce "
            "denies high-confidence guesses and tells the agent to retry with neutral "
            "terms. Checks web_search, web_fetch, web_read, nimble_research, "
            "nimble_extract and native WebSearch/WebFetch inputs. State is per "
            "conversation. Not a security control: provider-hosted search, shell HTTP, "
            "browser typing and opaque MCP wrappers are not covered."
        ),
        "params_schema": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": sorted(_MODES),
                    "default": "observe",
                    "description": (
                        "observe reports findings and always allows; enforce denies "
                        "high-confidence guesses."
                    ),
                },
                "tools": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": list(DEFAULT_SEARCH_TOOLS),
                    "description": "Tool names whose search inputs are checked.",
                },
            },
            "required": [],
        },
        "params_validator": _validate_params,
    },
]
