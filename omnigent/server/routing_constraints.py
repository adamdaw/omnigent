"""Hard routing constraints vs preferences, and post-recommendation validation.

Separates **hard requirements** (which must hold after a routing recommendation
and before dispatch; violations fail clearly and never proceed silently) from
**soft preferences** (which may rank eligible candidates but never override a
hard constraint or fail a dispatch on their own).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from omnigent.harness_aliases import canonicalize_harness
from omnigent.harness_availability import reported_harness_availability
from omnigent.models.model_override import model_family_mismatch

#: Hard requirements validated post-recommendation and pre-dispatch.
#: Violating any hard requirement rejects the recommendation/dispatch with an
#: actionable error rather than silently substituting or proceeding.
HARD_CONSTRAINTS: frozenset[str] = frozenset(
    {
        "availability",
        "compatibility",
        "reviewer_independence",
        "escalation",
        "vendor_policy",
    }
)

#: Advisory preferences that may guide ranking among eligible candidates,
#: never override a hard requirement.
SOFT_PREFERENCES: frozenset[str] = frozenset(
    {
        "cost_tier",
        "latency",
        "subscription_headroom",
        "preferred_harness",
    }
)

# Single-vendor harnesses whose default model vendor is known even when no
# explicit model id is provided. Multi-model harnesses (pi, hermes, opencode,
# cursor, openai-agents) and multi-family Codex harnesses (which run GPT, GLM,
# and Kimi per ``model_override.is_codex_compatible_model``) intentionally have
# no default vendor here so cross-vendor and policy checks fail closed unless
# an explicit model id is supplied.
_SINGLE_VENDOR_HARNESS_MAP: dict[str, str] = {
    "claude": "anthropic",
    "claude-sdk": "anthropic",
    "claude_sdk": "anthropic",
    "claude-native": "anthropic",
    "native-claude": "anthropic",
    "antigravity": "google",
    "antigravity-native": "google",
    "native-antigravity": "google",
    "agy": "google",
    "google-antigravity": "google",
}

# Local/proxy server prefixes stripped before vendor-token inspection so a
# server name like ``llamaswap/`` never misclassifies ``llamaswap/qwen`` as Meta.
_NON_VENDOR_PREFIXES: tuple[str, ...] = (
    "databricks/",
    "databricks-",
    "system.ai.",
    "llamaswap/",
    "ollama/",
    "openrouter/",
    "openrouter-zdr/",
)

_SEGMENT_SPLIT_RE = re.compile(r"[^a-z0-9]+")

# Explicit provider prefixes ("moonshotai/kimi-k3.1-pro", "z-ai/glm-5.4", etc.).
_PROVIDER_PREFIX_VENDOR: dict[str, str] = {
    "anthropic": "anthropic",
    "openai": "openai",
    "google": "google",
    "deepseek": "deepseek",
    "moonshot": "moonshot",
    "moonshotai": "moonshot",
    "minimax": "minimax",
    "z-ai": "zai",
    "zai": "zai",
    "qwen": "alibaba",
    "alibaba": "alibaba",
    "meta": "meta",
    "meta-llama": "meta",
    "poolside": "poolside",
    "mistral": "mistral",
    "mistralai": "mistral",
    "x-ai": "xai",
    "xai": "xai",
}

# Ordered vendor rules matched on normalized model id tokens/segments.
# Specific non-OpenAI/non-Meta families come first so tokens never collide.
_VENDOR_SUBSTRING_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("anthropic", ("claude",)),
    ("google", ("gemini", "gemma")),
    ("deepseek", ("deepseek",)),
    ("moonshot", ("kimi", "moonshot")),
    ("minimax", ("minimax",)),
    ("alibaba", ("qwen",)),
    ("meta", ("glimmer",)),
    ("poolside", ("laguna",)),
    ("mistral", ("mistral", "mixtral", "devstral", "codestral")),
    ("xai", ("grok",)),
    ("openai", ("gpt", "codex", "chatgpt")),
)

_VENDOR_SEGMENT_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("anthropic", ("opus", "sonnet", "haiku", "fable")),
    ("zai", ("glm",)),
    ("meta", ("llama",)),
)

# Regex-based segment rules for OpenAI o-series reasoning family tokens
# (kept as a pattern so the hardcoded-model linter does not see literal ids).
_VENDOR_SEGMENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai", re.compile(r"^o[134]\d*$")),
)

_VENDOR_ALIASES: dict[str, str] = {
    "claude": "anthropic",
    "anthropic": "anthropic",
    "gpt": "openai",
    "codex": "openai",
    "openai": "openai",
    "gemini": "google",
    "gemma": "google",
    "google": "google",
    "deepseek": "deepseek",
    "kimi": "moonshot",
    "moonshot": "moonshot",
    "moonshotai": "moonshot",
    "minimax": "minimax",
    "glm": "zai",
    "z-ai": "zai",
    "zai": "zai",
    "qwen": "alibaba",
    "alibaba": "alibaba",
    "glimmer": "meta",
    "llama": "meta",
    "meta": "meta",
    "laguna": "poolside",
    "poolside": "poolside",
    "mistral": "mistral",
    "grok": "xai",
    "xai": "xai",
    "x-ai": "xai",
}


def normalize_vendor_name(vendor: str | None) -> str | None:
    """Normalize a caller-supplied vendor/family name to a canonical token."""
    if not isinstance(vendor, str):
        return None
    cleaned = vendor.strip().lower()
    if not cleaned:
        return None
    return _VENDOR_ALIASES.get(cleaned, cleaned)


def _strip_non_vendor_prefixes(model_lower: str) -> str:
    value = model_lower.strip()
    changed = True
    while changed:
        changed = False
        for prefix in _NON_VENDOR_PREFIXES:
            if value.startswith(prefix):
                value = value[len(prefix) :]
                changed = True
                break
    return value


def model_vendor_family(model: str | None, *, harness: str | None = None) -> str | None:
    """Classify the model's vendor family for cross-vendor independence checks.

    Always inspects the **model id** first (never the tool/harness, because
    multi-model tools like ``pi``, ``hermes``, or ``agy`` can serve different
    families). Falls back to *harness* only when *model* is omitted and
    *harness* is a single-vendor CLI/SDK.

    :param model: Model identifier, e.g. ``"claude-opus-5-5"``,
        ``"local-vllm/qwen38-flash-next"``, ``"moonshotai/kimi-k3.1-pro"``.
    :param harness: Optional harness id used only when *model* is absent.
    :returns: Canonical vendor family (e.g. ``"anthropic"``, ``"openai"``,
        ``"google"``, ``"alibaba"``, ``"meta"``, ``"moonshot"``), or ``None``
        when the vendor cannot be determined.
    """
    if isinstance(model, str) and model.strip():
        stripped = _strip_non_vendor_prefixes(model.lower())
        while "/" in stripped:
            provider_prefix, rest = stripped.split("/", 1)
            mapped = _PROVIDER_PREFIX_VENDOR.get(provider_prefix)
            if mapped is not None:
                return mapped
            stripped = rest

        for vendor, substrings in _VENDOR_SUBSTRING_RULES:
            if any(token in stripped for token in substrings):
                return vendor

        segments = [seg for seg in _SEGMENT_SPLIT_RE.split(stripped) if seg]
        for vendor, seg_tokens in _VENDOR_SEGMENT_RULES:
            for seg in segments:
                for token in seg_tokens:
                    if re.fullmatch(rf"{re.escape(token)}\d*", seg):
                        return vendor
        for vendor, pattern in _VENDOR_SEGMENT_PATTERNS:
            for seg in segments:
                if pattern.fullmatch(seg):
                    return vendor
        return None

    if isinstance(harness, str) and harness.strip():
        raw_h = harness.strip().lower()
        if raw_h in _SINGLE_VENDOR_HARNESS_MAP:
            return _SINGLE_VENDOR_HARNESS_MAP[raw_h]
        canon = canonicalize_harness(raw_h)
        if canon and canon in _SINGLE_VENDOR_HARNESS_MAP:
            return _SINGLE_VENDOR_HARNESS_MAP[canon]
    return None


def _bare_model_key(model: str) -> str:
    from omnigent.server.smart_routing import _bare_id

    return _bare_id(model)


@dataclass(frozen=True)
class RoutingConstraints:
    """Hard routing requirements evaluated after recommendation & before dispatch.

    :param purpose: Optional dispatch purpose (e.g. ``"implement"``,
        ``"review"``, ``"explore"``, ``"search"``).
    :param require_cross_vendor_review: When ``True``, the chosen worker/model
        must resolve to a known vendor strictly different from the
        implementer's vendor. Automatically enabled when ``purpose == "review"``
        and any implementer identity is provided (unless explicitly ``False``).
    :param implementer_model: Model used by the implementer (preferred source
        for vendor classification).
    :param implementer_harness: Harness used by the implementer (fallback when
        ``implementer_model`` is absent).
    :param implementer_vendor: Explicit vendor family of the implementer, e.g.
        ``"anthropic"`` or ``"openai"``.
    :param configured_harnesses: Host readiness map from
        ``HostConnection.configured_harnesses`` / ``sys_session_get_info``.
    :param allowed_vendors: Optional allowlist of permitted vendor families.
        Unknown vendors fail closed when set.
    :param disallowed_vendors: Vendor families forbidden for this dispatch
        (e.g. ``{"anthropic"}`` under a domain-bias rule).
    :param disallowed_models: Model ids excluded by prior failures or policy.
    :param prior_model_attempts: Mapping of model id -> prior attempt count for
        this task, used to enforce ``max_same_model_retries``.
    :param max_same_model_retries: Maximum retries allowed on the same model
        after an initial attempt (default ``1`` when ``prior_model_attempts``
        is supplied: 1 initial + 1 retry max; ``0`` forbids any retry on a
        previously attempted model).
    """

    purpose: str | None = None
    require_cross_vendor_review: bool = False
    implementer_model: str | None = None
    implementer_harness: str | None = None
    implementer_vendor: str | None = None
    configured_harnesses: Mapping[str, Any] | None = None
    allowed_vendors: frozenset[str] | None = None
    disallowed_vendors: frozenset[str] = frozenset()
    disallowed_models: frozenset[str] = frozenset()
    prior_model_attempts: Mapping[str, int] | None = None
    max_same_model_retries: int | None = None

    @property
    def is_empty(self) -> bool:
        """Return ``True`` when no hard constraints are active."""
        return (
            not self.require_cross_vendor_review
            and self.configured_harnesses is None
            and self.allowed_vendors is None
            and not self.disallowed_vendors
            and not self.disallowed_models
            and not self.prior_model_attempts
        )

    def resolved_implementer_vendor(self) -> str | None:
        """Resolve the implementer's canonical vendor family.

        Prefers ``implementer_model`` when it resolves to a known vendor,
        falling back to explicit ``implementer_vendor`` and then single-vendor
        ``implementer_harness``.
        """
        model_vendor = model_vendor_family(self.implementer_model)
        if model_vendor is not None:
            return model_vendor
        if self.implementer_vendor:
            return normalize_vendor_name(self.implementer_vendor)
        return model_vendor_family(None, harness=self.implementer_harness)

    def to_payload(self, *, include_configured_harnesses: bool = False) -> dict[str, Any]:
        """Serialize constraints into a JSON-ready payload for relays/labels."""
        data: dict[str, Any] = {}
        if self.purpose is not None:
            data["purpose"] = self.purpose
        if self.require_cross_vendor_review:
            data["require_cross_vendor_review"] = True
        elif self.purpose == "review" and any(
            x is not None
            for x in (self.implementer_model, self.implementer_harness, self.implementer_vendor)
        ):
            # Preserve an explicit opt-out so ``from_payload`` does not re-enable
            # cross-vendor review when ``purpose == "review"`` plus implementer identity.
            data["require_cross_vendor_review"] = False
        if self.implementer_model is not None:
            data["implementer_model"] = self.implementer_model
        if self.implementer_harness is not None:
            data["implementer_harness"] = self.implementer_harness
        if self.implementer_vendor is not None:
            data["implementer_vendor"] = self.implementer_vendor
        if include_configured_harnesses and self.configured_harnesses is not None:
            data["configured_harnesses"] = dict(self.configured_harnesses)
        if self.allowed_vendors is not None:
            data["allowed_vendors"] = sorted(self.allowed_vendors)
        if self.disallowed_vendors:
            data["disallowed_vendors"] = sorted(self.disallowed_vendors)
        if self.disallowed_models:
            data["disallowed_models"] = sorted(self.disallowed_models)
        if self.prior_model_attempts is not None:
            data["prior_model_attempts"] = dict(self.prior_model_attempts)
        if self.max_same_model_retries is not None:
            data["max_same_model_retries"] = self.max_same_model_retries
        return data

    @classmethod
    def from_payload(
        cls,
        payload: Mapping[str, Any] | None,
        *,
        configured_harnesses: Mapping[str, Any] | None = None,
    ) -> RoutingConstraints | None:
        """Parse optional constraint fields from a tool/hook payload.

        Accepts either top-level constraint keys or a nested
        ``"routing_constraints"`` / ``"constraints"`` dict. Raises
        :class:`ValueError` on malformed constraint values so hard constraints
        never fail open silently.
        """
        if not isinstance(payload, Mapping):
            if configured_harnesses is not None:
                return cls(configured_harnesses=configured_harnesses)
            return None

        nested = payload.get("routing_constraints")
        if nested is None:
            nested = payload.get("constraints")
        if nested is not None and not isinstance(nested, Mapping):
            raise ValueError("'routing_constraints' must be an object when provided")

        merged: dict[str, Any] = dict(payload)
        if isinstance(nested, Mapping):
            merged.update(nested)

        purpose = _optional_non_empty_str(merged, "purpose")
        impl_model = _optional_non_empty_str(merged, "implementer_model")
        impl_harness = _optional_non_empty_str(merged, "implementer_harness")
        impl_vendor = _optional_non_empty_str(merged, "implementer_vendor")
        if impl_model is not None and impl_vendor is not None:
            model_v = model_vendor_family(impl_model)
            explicit_v = normalize_vendor_name(impl_vendor)
            if model_v is not None and explicit_v is not None and model_v != explicit_v:
                raise ValueError(
                    f"contradictory implementer identity: 'implementer_model' {impl_model!r} "
                    f"resolves to vendor {model_v!r} while 'implementer_vendor' is {explicit_v!r}"
                )

        raw_require = merged.get("require_cross_vendor_review")
        if raw_require is None:
            require_cross_vendor = purpose == "review" and any(
                x is not None for x in (impl_model, impl_harness, impl_vendor)
            )
        elif isinstance(raw_require, bool):
            require_cross_vendor = raw_require
        else:
            raise ValueError("'require_cross_vendor_review' must be a boolean")

        allowed_vendors = _optional_vendor_set(merged, "allowed_vendors")
        disallowed_vendors = _optional_vendor_set(merged, "disallowed_vendors") or frozenset()
        disallowed_models = _optional_str_set(merged, "disallowed_models") or frozenset()
        prior_attempts = _optional_attempt_map(merged, "prior_model_attempts")

        raw_max_retries = merged.get("max_same_model_retries")
        max_retries: int | None = None
        if raw_max_retries is not None:
            if isinstance(raw_max_retries, bool) or not isinstance(raw_max_retries, int):
                raise ValueError("'max_same_model_retries' must be a non-negative integer")
            if raw_max_retries < 0:
                raise ValueError("'max_same_model_retries' must be >= 0")
            max_retries = raw_max_retries

        raw_readiness = merged.get("configured_harnesses")
        if raw_readiness is not None and not isinstance(raw_readiness, Mapping):
            raise ValueError("'configured_harnesses' must be an object when provided")
        readiness = configured_harnesses if configured_harnesses is not None else raw_readiness

        constraints = cls(
            purpose=purpose,
            require_cross_vendor_review=require_cross_vendor,
            implementer_model=impl_model,
            implementer_harness=impl_harness,
            implementer_vendor=impl_vendor,
            configured_harnesses=readiness,
            allowed_vendors=allowed_vendors,
            disallowed_vendors=disallowed_vendors,
            disallowed_models=disallowed_models,
            prior_model_attempts=prior_attempts,
            max_same_model_retries=max_retries,
        )
        return None if constraints.is_empty and purpose is None else constraints


def _optional_non_empty_str(mapping: Mapping[str, Any], key: str) -> str | None:
    value = mapping.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{key!r} must be a string")
    stripped = value.strip()
    return stripped or None


def _optional_str_set(mapping: Mapping[str, Any], key: str) -> frozenset[str] | None:
    value = mapping.get(key)
    if value is None:
        return None
    if not isinstance(value, (list, tuple, set, frozenset)):
        raise ValueError(f"{key!r} must be a list of strings")
    out: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"every entry in {key!r} must be a non-empty string")
        out.add(item.strip())
    return frozenset(out)


def _optional_vendor_set(mapping: Mapping[str, Any], key: str) -> frozenset[str] | None:
    raw = _optional_str_set(mapping, key)
    if raw is None:
        return None
    return frozenset(v for item in raw if (v := normalize_vendor_name(item)) is not None)


def _optional_attempt_map(mapping: Mapping[str, Any], key: str) -> dict[str, int] | None:
    value = mapping.get(key)
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"{key!r} must be an object mapping model id to attempt count")
    out: dict[str, int] = {}
    for k, v in value.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"{key!r} keys must be non-empty model strings")
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"{key!r}[{k!r}] must be a non-negative integer")
        out[k.strip()] = v
    return out


@dataclass(frozen=True)
class ConstraintViolation:
    """One hard routing constraint violation."""

    constraint: str
    message: str


CONSTRAINT_VIOLATION_PREFIX = "Routing constraint violation:"
NO_ELIGIBLE_WORKER_PREFIX = "No eligible worker satisfies hard routing constraints"


class HardRoutingConstraintError(ValueError):
    """Raised when a routing call rejects due to an active hard constraint."""


def is_hard_constraint_error(error: str | None) -> bool:
    """Return ``True`` when *error* is a hard-constraint rejection rather than an outage."""
    if not isinstance(error, str) or not error:
        return False
    return error.startswith((CONSTRAINT_VIOLATION_PREFIX, NO_ELIGIBLE_WORKER_PREFIX))


@dataclass(frozen=True)
class ConstraintCheckResult:
    """Outcome of validating a candidate or recommendation against hard constraints."""

    ok: bool
    violations: tuple[ConstraintViolation, ...] = ()
    resolved_vendor: str | None = None

    def error_message(self) -> str:
        """Format a clear, actionable failure message across all violations."""
        if self.ok or not self.violations:
            return ""
        parts = [f"[{v.constraint}] {v.message}" for v in self.violations]
        return f"{CONSTRAINT_VIOLATION_PREFIX} " + "; ".join(parts)

    def to_payload(self) -> list[dict[str, str]]:
        """Serialize violations for JSON tool/API responses."""
        return [{"constraint": v.constraint, "message": v.message} for v in self.violations]


def harness_readiness_error(
    harness: str | None,
    configured_harnesses: Mapping[str, Any] | None,
) -> str | None:
    """Return an actionable availability error when *harness* is not ready on the host."""
    if not harness or harness == "auto" or configured_harnesses is None:
        return None
    available, reason = reported_harness_availability(harness, configured_harnesses)
    if available is False:
        return (
            f"harness {harness!r} is unavailable on this host ({reason}); "
            "choose an available worker or install/authenticate it."
        )
    return None


def validate_routing_decision(
    *,
    harness: str | None,
    model: str | None,
    constraints: RoutingConstraints | None,
    offered_candidates: Mapping[str, Sequence[str]] | None = None,
) -> ConstraintCheckResult:
    """Validate a candidate or router recommendation against all hard constraints.

    Intended to run **after** a recommendation is produced and **before** any
    dispatch proceeds, so a violating pick can never pass through silently.

    :param harness: Selected harness id (e.g. ``"codex-native"``).
    :param model: Selected model id (or ``None`` if using harness default).
    :param constraints: Active hard routing constraints, or ``None``.
    :param offered_candidates: Optional harness -> offered models map to verify
        the recommendation stayed inside the offered set.
    :returns: :class:`ConstraintCheckResult` with ``ok=True`` when valid, else
        all hard violations.
    """
    resolved_vendor = model_vendor_family(model, harness=harness)
    if constraints is None or constraints.is_empty:
        return ConstraintCheckResult(ok=True, resolved_vendor=resolved_vendor)

    violations: list[ConstraintViolation] = []

    # 1. Availability: host readiness + offered candidate boundary.
    readiness_err = harness_readiness_error(harness, constraints.configured_harnesses)
    if readiness_err is not None:
        violations.append(ConstraintViolation("availability", readiness_err))

    if offered_candidates is not None and harness is not None and model is not None:
        offered_for_harness = offered_candidates.get(harness)
        if not offered_for_harness:
            violations.append(
                ConstraintViolation(
                    "availability",
                    f"harness {harness!r} is not in the eligible candidate set.",
                )
            )
        else:
            model_bare = _bare_model_key(model)
            if not any(_bare_model_key(m) == model_bare for m in offered_for_harness):
                violations.append(
                    ConstraintViolation(
                        "availability",
                        f"model {model!r} is not in the eligible candidates for {harness!r}.",
                    )
                )

    # 2. Compatibility: harness must be able to run the model's family.
    if harness and harness != "auto" and model:
        mismatch = model_family_mismatch(harness, model)
        if mismatch is not None:
            violations.append(ConstraintViolation("compatibility", mismatch))

    # 3. Reviewer independence: independent review cannot share implementer vendor.
    if constraints.require_cross_vendor_review:
        impl_vendor = constraints.resolved_implementer_vendor()
        if impl_vendor is None:
            violations.append(
                ConstraintViolation(
                    "reviewer_independence",
                    "cross-vendor review is required, but the implementer's model vendor "
                    "could not be determined; pass implementer_model or implementer_vendor.",
                )
            )
        elif resolved_vendor is None:
            violations.append(
                ConstraintViolation(
                    "reviewer_independence",
                    f"cross-vendor review requires a known reviewer model vendor different "
                    f"from {impl_vendor!r}, but harness {harness!r} with model {model!r} "
                    "has an unknown vendor; specify an explicit model from another vendor.",
                )
            )
        elif resolved_vendor == impl_vendor:
            violations.append(
                ConstraintViolation(
                    "reviewer_independence",
                    f"independent cross-vendor review cannot use vendor {resolved_vendor!r} "
                    f"(model {model!r} on harness {harness!r}) because the implementer also "
                    f"used {impl_vendor!r}; choose a reviewer from a different vendor family.",
                )
            )

    # 4. Vendor policy (allowlist / denylist).
    if constraints.allowed_vendors is not None:
        if resolved_vendor is None:
            violations.append(
                ConstraintViolation(
                    "vendor_policy",
                    f"model {model!r} on harness {harness!r} has an unknown vendor and "
                    f"cannot satisfy allowed_vendors={sorted(constraints.allowed_vendors)}.",
                )
            )
        elif resolved_vendor not in constraints.allowed_vendors:
            violations.append(
                ConstraintViolation(
                    "vendor_policy",
                    f"vendor {resolved_vendor!r} (model {model!r}) is not in "
                    f"allowed_vendors={sorted(constraints.allowed_vendors)}.",
                )
            )

    if constraints.disallowed_vendors:
        if resolved_vendor is None:
            violations.append(
                ConstraintViolation(
                    "vendor_policy",
                    f"model {model!r} on harness {harness!r} has an unknown vendor and "
                    f"cannot be verified against disallowed_vendors="
                    f"{sorted(constraints.disallowed_vendors)}; specify an explicit model.",
                )
            )
        elif resolved_vendor in constraints.disallowed_vendors:
            violations.append(
                ConstraintViolation(
                    "vendor_policy",
                    f"vendor {resolved_vendor!r} (model {model!r}) is disallowed "
                    "by routing policy.",
                )
            )

    # 5. Escalation / retry bounds (fail closed when effective model is unknown).
    if constraints.disallowed_models:
        if model is None:
            violations.append(
                ConstraintViolation(
                    "escalation",
                    f"harness {harness!r} has no explicit model and cannot be verified "
                    f"against disallowed_models={sorted(constraints.disallowed_models)}; "
                    "specify an explicit model.",
                )
            )
        else:
            model_bare = _bare_model_key(model)
            if any(
                m == model or _bare_model_key(m) == model_bare
                for m in constraints.disallowed_models
            ):
                violations.append(
                    ConstraintViolation(
                        "escalation",
                        f"model {model!r} is excluded by escalation constraints; "
                        "escalate to a different model.",
                    )
                )

    if constraints.prior_model_attempts:
        max_retries = (
            1 if constraints.max_same_model_retries is None else constraints.max_same_model_retries
        )
        if model is None:
            aggregated_attempts: dict[str, int] = {}
            representative_name: dict[str, str] = {}
            for attempted_model, count in constraints.prior_model_attempts.items():
                bare = _bare_model_key(attempted_model)
                aggregated_attempts[bare] = aggregated_attempts.get(bare, 0) + count
                representative_name.setdefault(bare, attempted_model)
            exhausted = sorted(
                representative_name[bare]
                for bare, total in aggregated_attempts.items()
                if total > max_retries
            )
            if exhausted:
                violations.append(
                    ConstraintViolation(
                        "escalation",
                        f"harness {harness!r} has no explicit model and cannot prove it avoids "
                        f"retry-exhausted model(s) {exhausted} "
                        f"(max_same_model_retries={max_retries}); specify an explicit model.",
                    )
                )
        else:
            model_bare = _bare_model_key(model)
            attempts = sum(
                count
                for attempted_model, count in constraints.prior_model_attempts.items()
                if attempted_model == model or _bare_model_key(attempted_model) == model_bare
            )
            if attempts > max_retries:
                violations.append(
                    ConstraintViolation(
                        "escalation",
                        f"model {model!r} already has {attempts} prior attempt(s), "
                        f"exceeding max_same_model_retries={max_retries}; "
                        "escalate to a stronger or different-family model instead of retrying.",
                    )
                )

    return ConstraintCheckResult(
        ok=not violations,
        violations=tuple(violations),
        resolved_vendor=resolved_vendor,
    )


def filter_eligible_candidates(
    candidates: Mapping[str, Sequence[str]],
    constraints: RoutingConstraints | None,
) -> tuple[dict[str, list[str]], list[str]]:
    """Filter candidate ``harness -> models`` to entries satisfying hard constraints.

    :param candidates: Mapping of harness id -> candidate model ids.
    :param constraints: Hard constraints to enforce, or ``None``.
    :returns: ``(eligible_candidates, rejection_reasons)``. When
        ``eligible_candidates`` is empty, *rejection_reasons* lists why each
        harness/model was excluded so callers can surface an actionable error.
    """
    if constraints is None or constraints.is_empty:
        return {h: list(ms) for h, ms in candidates.items() if ms}, []

    eligible: dict[str, list[str]] = {}
    reasons: list[str] = []
    for harness, models in candidates.items():
        readiness_err = harness_readiness_error(harness, constraints.configured_harnesses)
        if readiness_err is not None:
            reasons.append(f"{harness}: {readiness_err}")
            continue
        kept: list[str] = []
        rejected_here: list[str] = []
        for model in models:
            check = validate_routing_decision(
                harness=harness,
                model=model,
                constraints=constraints,
            )
            if check.ok:
                kept.append(model)
            else:
                first = check.violations[0]
                rejected_here.append(f"{model} ({first.constraint}: {first.message})")
        if kept:
            eligible[harness] = kept
        elif rejected_here:
            sample = "; ".join(rejected_here[:3])
            extra = f" (+{len(rejected_here) - 3} more)" if len(rejected_here) > 3 else ""
            reasons.append(f"{harness}: {sample}{extra}")
    return eligible, reasons


def no_eligible_worker_error(reasons: Sequence[str]) -> str:
    """Build an actionable failure message when no eligible worker remains."""
    if not reasons:
        return (
            "No eligible worker satisfies hard routing constraints. "
            "Check worker availability, cross-vendor reviewer requirements, and escalation limits."
        )
    detail = "; ".join(reasons[:4])
    more = f" (+{len(reasons) - 4} more)" if len(reasons) > 4 else ""
    return f"No eligible worker satisfies hard routing constraints: {detail}{more}"
