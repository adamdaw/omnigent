"""Structured delegation handoff contract for sub-agent dispatch (Smart Routing WS3).

Makes delegated tasks self-contained, auditable, and measurable for WS4/UNAGI
outcome evaluations:

- Callers may attach a structured ``handoff`` object to ``sys_session_send`` on
  initial sub-agent creation (create-time only, immutable once persisted).
- Unknown keys, empty goals, malformed arrays, or oversized payloads fail closed
  before creating the child session.
- Persisted session labels record both the canonical JSON contract
  (``omnigent.delegation.handoff``) and an explicit presence marker
  (``omnigent.delegation.handoff_present = "1"``) so downstream evaluations can
  measure handoff presence vs. clarification/relay/resumption cost.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

DELEGATION_HANDOFF_LABEL_KEY = "omnigent.delegation.handoff"
DELEGATION_HANDOFF_PRESENT_LABEL_KEY = "omnigent.delegation.handoff_present"
DELEGATION_HANDOFF_SCHEMA_VERSION = 1

_MAX_GOAL_CHARS = 2000
_MAX_ITEM_CHARS = 500
_MAX_ITEMS_PER_LIST = 20
_MAX_RETURN_FORMAT_CHARS = 200
_MAX_SERIALIZED_LABEL_CHARS = 8192

_ALLOWED_HANDOFF_KEYS = frozenset(
    {
        "goal",
        "scope_paths",
        "acceptance_criteria",
        "verification_commands",
        "non_goals",
        "context_refs",
        "return_format",
        "schema_version",
    }
)


def _normalize_string_tuple(
    raw: Any,
    *,
    field: str,
    max_items: int = _MAX_ITEMS_PER_LIST,
    max_chars: int = _MAX_ITEM_CHARS,
) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise ValueError(f"handoff.{field} must be a list of non-empty strings")
    if len(raw) > max_items:
        raise ValueError(f"handoff.{field} supports at most {max_items} items (got {len(raw)})")
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"handoff.{field} items must be non-empty strings")
        cleaned = item.strip()
        if len(cleaned) > max_chars:
            raise ValueError(
                f"handoff.{field} item exceeds {max_chars} characters (got {len(cleaned)})"
            )
        if cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return tuple(out)


@dataclass(frozen=True)
class DelegationHandoff:
    """Immutable, validated delegation contract attached to a child session."""

    goal: str
    scope_paths: tuple[str, ...] = ()
    acceptance_criteria: tuple[str, ...] = ()
    verification_commands: tuple[str, ...] = ()
    non_goals: tuple[str, ...] = ()
    context_refs: tuple[str, ...] = ()
    return_format: str | None = None
    schema_version: int = DELEGATION_HANDOFF_SCHEMA_VERSION

    @classmethod
    def from_payload(cls, raw: Any) -> DelegationHandoff:
        """Parse and strictly validate a ``handoff`` payload dict."""
        if not isinstance(raw, Mapping):
            raise ValueError("handoff must be a JSON object")

        unknown = sorted(str(k) for k in raw if k not in _ALLOWED_HANDOFF_KEYS)
        if unknown:
            raise ValueError(f"handoff contains unknown field(s): {', '.join(unknown)}")

        raw_version = raw.get("schema_version", DELEGATION_HANDOFF_SCHEMA_VERSION)
        if isinstance(raw_version, bool) or not isinstance(raw_version, int):
            raise ValueError("handoff.schema_version must be an integer")
        if raw_version != DELEGATION_HANDOFF_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported handoff.schema_version {raw_version!r}; "
                f"expected {DELEGATION_HANDOFF_SCHEMA_VERSION}"
            )

        raw_goal = raw.get("goal")
        if not isinstance(raw_goal, str) or not raw_goal.strip():
            raise ValueError("handoff.goal must be a non-empty string")
        goal = raw_goal.strip()
        if len(goal) > _MAX_GOAL_CHARS:
            raise ValueError(
                f"handoff.goal exceeds {_MAX_GOAL_CHARS} characters (got {len(goal)})"
            )

        scope_paths = _normalize_string_tuple(raw.get("scope_paths"), field="scope_paths")
        acceptance_criteria = _normalize_string_tuple(
            raw.get("acceptance_criteria"), field="acceptance_criteria"
        )
        verification_commands = _normalize_string_tuple(
            raw.get("verification_commands"), field="verification_commands"
        )
        non_goals = _normalize_string_tuple(raw.get("non_goals"), field="non_goals")
        context_refs = _normalize_string_tuple(raw.get("context_refs"), field="context_refs")

        raw_ret = raw.get("return_format")
        return_format: str | None = None
        if raw_ret is not None:
            if not isinstance(raw_ret, str) or not raw_ret.strip():
                raise ValueError("handoff.return_format must be a non-empty string when provided")
            return_format = raw_ret.strip()
            if len(return_format) > _MAX_RETURN_FORMAT_CHARS:
                raise ValueError(
                    f"handoff.return_format exceeds {_MAX_RETURN_FORMAT_CHARS} characters"
                )

        handoff = cls(
            goal=goal,
            scope_paths=scope_paths,
            acceptance_criteria=acceptance_criteria,
            verification_commands=verification_commands,
            non_goals=non_goals,
            context_refs=context_refs,
            return_format=return_format,
            schema_version=raw_version,
        )
        encoded = encode_delegation_handoff_label(handoff)
        if len(encoded) > _MAX_SERIALIZED_LABEL_CHARS:
            raise ValueError(
                f"serialized handoff exceeds {_MAX_SERIALIZED_LABEL_CHARS} characters "
                f"(got {len(encoded)})"
            )
        return handoff

    def to_payload(self) -> dict[str, Any]:
        """Return compact canonical JSON-serializable dict representation."""
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "goal": self.goal,
        }
        if self.scope_paths:
            out["scope_paths"] = list(self.scope_paths)
        if self.acceptance_criteria:
            out["acceptance_criteria"] = list(self.acceptance_criteria)
        if self.verification_commands:
            out["verification_commands"] = list(self.verification_commands)
        if self.non_goals:
            out["non_goals"] = list(self.non_goals)
        if self.context_refs:
            out["context_refs"] = list(self.context_refs)
        if self.return_format is not None:
            out["return_format"] = self.return_format
        return out

    def declared_fields(self) -> list[str]:
        """Sorted list of populated semantic fields (for handle/telemetry reporting)."""
        fields = ["goal"]
        if self.scope_paths:
            fields.append("scope_paths")
        if self.acceptance_criteria:
            fields.append("acceptance_criteria")
        if self.verification_commands:
            fields.append("verification_commands")
        if self.non_goals:
            fields.append("non_goals")
        if self.context_refs:
            fields.append("context_refs")
        if self.return_format is not None:
            fields.append("return_format")
        return fields

    def render_prompt_block(self) -> str:
        """Render a deterministic, compact handoff block for the initial worker turn."""
        lines: list[str] = [
            f"[Delegation Handoff Contract v{self.schema_version}]",
            f"Goal: {self.goal}",
        ]
        if self.scope_paths:
            lines.append("Scope paths:")
            lines.extend(f"- {p}" for p in self.scope_paths)
        if self.acceptance_criteria:
            lines.append("Acceptance criteria:")
            lines.extend(f"- {c}" for c in self.acceptance_criteria)
        if self.verification_commands:
            lines.append("Verification commands:")
            lines.extend(f"- `{cmd}`" for cmd in self.verification_commands)
        if self.non_goals:
            lines.append("Non-goals / out of scope:")
            lines.extend(f"- {ng}" for ng in self.non_goals)
        if self.context_refs:
            lines.append("Context refs:")
            lines.extend(f"- {ref}" for ref in self.context_refs)
        if self.return_format is not None:
            lines.append(f"Return format: {self.return_format}")
        lines.append("[/Delegation Handoff Contract]")
        return "\n".join(lines)


def encode_delegation_handoff_label(handoff: DelegationHandoff) -> str:
    """Serialize *handoff* into a compact JSON string for session labels."""
    return json.dumps(handoff.to_payload(), sort_keys=True, separators=(",", ":"))


def parse_delegation_handoff_label(
    labels: Mapping[str, str] | None,
) -> DelegationHandoff | None:
    """Parse ``DELEGATION_HANDOFF_LABEL_KEY`` from *labels*, raising on corruption."""
    if not labels or DELEGATION_HANDOFF_LABEL_KEY not in labels:
        return None
    raw = labels.get(DELEGATION_HANDOFF_LABEL_KEY)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"label {DELEGATION_HANDOFF_LABEL_KEY!r} must be a non-empty JSON object")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"label {DELEGATION_HANDOFF_LABEL_KEY!r} contains invalid JSON: {exc}"
        ) from exc
    if not isinstance(parsed, Mapping):
        raise ValueError(f"label {DELEGATION_HANDOFF_LABEL_KEY!r} must decode to a JSON object")
    return DelegationHandoff.from_payload(parsed)


def has_delegation_handoff_label(labels: Mapping[str, str] | None) -> bool:
    """Return ``True`` only when both the presence marker and handoff payload exist."""
    return (
        bool(labels)
        and labels.get(DELEGATION_HANDOFF_PRESENT_LABEL_KEY) == "1"
        and bool(labels.get(DELEGATION_HANDOFF_LABEL_KEY))
    )
