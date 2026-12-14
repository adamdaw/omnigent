"""Detect Google Antigravity (``agy``) credentials for ``antigravity-native``.

The ``agy`` CLI authenticates via a browser OAuth flow on first interactive run
— it has no ``agy login`` / ``agy auth status`` subcommand. *Where* and *how* it
persists the resulting token is **platform-specific**:

As of agy 1.1.13, it can instead use a non-empty ambient ``GEMINI_API_KEY``
with ``modelProvider: "gemini"`` in its settings.

- macOS through agy 1.0.10 writes ``~/.gemini/oauth_creds.json`` — a flat
  OAuth2 object (verified live against agy 1.0.10)::

      {"access_token": "ya29.…", "refresh_token": "1//0g…",
       "expiry_date": …, "id_token": "eyJ…", "scope": "…", "token_type": "Bearer"}

- Linux on agy 1.0.10 writes ``~/.gemini/antigravity-cli/antigravity-oauth-token``
  — the OAuth object **nested under** ``token`` (verified live):

  .. code-block:: json

      {"auth_method": "oauth",
       "token": {"access_token": "ya29.…", "refresh_token": "1//0g…",
                 "token_type": "Bearer", "expiry": "…"}}

- Google documents OS keyring storage (macOS Keychain, Linux Secret
  Service/dbus, or Windows Credential Manager) at
  https://antigravity.google/docs/cli/install/. Keyring-only storage was
  observed with agy 1.2.8 on Linux.

Detection accepts the API key first, then legacy token files, then asks the CLI
via :func:`omnigent.onboarding.harness_install.harness_cli_logged_in`. Its
bounded, non-interactive ``agy models`` probe reads credentials wherever agy
stored them and exits 0 only when signed in.

The fallback asks the CLI rather than inspecting
``~/.gemini/antigravity-cli/settings.json`` because omnigent's own CLI launch
path creates that file under the real home before agy ever starts
(:func:`omnigent.harnesses.antigravity_native.bridge.ensure_agy_feedback_survey_disabled`).
Its presence proves only that omnigent ran, not that anyone signed in, so
keying on it would leave the credential gate permanently satisfied. Nothing
omnigent writes can make ``agy models`` exit 0.

Like :func:`omnigent.onboarding.ambient.codex_auth_has_credential` and
:func:`omnigent.onboarding.ambient.claude_auth_has_credential`, the file check
cannot detect server-side revocation — its job is to reject the "no-credential /
file-empty / file-corrupt" cases. On the rare machine carrying *both* files —
e.g. a home directory migrated across OSes — a stale token could read as
logged-in; that is benign (agy re-drives OAuth on launch) and ``agy models``
remains the authoritative check.

This module feeds a readiness path that must never raise, so every probe turns
failure — an unreadable home, a missing ``agy`` binary, a hung or non-zero
``agy models`` — into ``False``.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from omnigent.onboarding import harness_install
from omnigent.onboarding.provider_config import GEMINI_FAMILY

_GEMINI_DIR: Path = Path(os.path.expanduser("~")) / ".gemini"

# Where older ``agy`` versions write their OAuth token after sign-in. The
# location is platform-specific (verified against agy 1.0.10), so detection
# checks both: macOS uses ``oauth_creds.json``; Linux uses
# ``antigravity-cli/antigravity-oauth-token``.
DEFAULT_GEMINI_OAUTH_CREDS: Path = _GEMINI_DIR / "oauth_creds.json"
LINUX_GEMINI_OAUTH_TOKEN: Path = _GEMINI_DIR / "antigravity-cli" / "antigravity-oauth-token"
GEMINI_OAUTH_CRED_PATHS: tuple[Path, ...] = (DEFAULT_GEMINI_OAUTH_CREDS, LINUX_GEMINI_OAUTH_TOKEN)

# The OAuth fields whose non-empty presence proves a completed sign-in. agy
# stores them flat (macOS) or nested under ``token`` (Linux); detection looks in
# both places.
_OAUTH_CRED_FIELDS: tuple[str, ...] = ("access_token", "refresh_token")
_GEMINI_API_KEY_ENV = "GEMINI_API_KEY"

_logger = logging.getLogger(__name__)

# Reads only the default Secret Service collection's ``Locked`` flag: no secret
# is read and no unlock prompt is raised. Prints e.g. ``b false``.
_SECRET_SERVICE_LOCKED_ARGV: tuple[str, ...] = (
    "busctl",
    "--user",
    "get-property",
    "org.freedesktop.secrets",
    "/org/freedesktop/secrets/aliases/default",
    "org.freedesktop.Secret.Collection",
    "Locked",
)
_SECRET_SERVICE_CHECK_TIMEOUT_S = 3.0
# agy run against a locked keyring times out and stops using the keyring for an
# hour, so Linux launches wait until the collection is known to be unlocked.
AGY_KEYRING_LOCKED_REASON = (
    "The login keyring is locked, so agy was not started. "
    "Unlock the login keyring, then agy will be detected."
)
# Unlocking does not help here: the lock state itself is unknown.
AGY_KEYRING_UNREADABLE_REASON = (
    "Could not read whether the login keyring is locked (busctl is missing, the "
    "user session bus is unreachable, or no Secret Service answered), so agy was "
    "not started. Make busctl and the user session bus available to Omnigent, or "
    "configure a Gemini API key."
)


def _file_carries_token(path: Path) -> bool:
    """Return whether a single creds file parses as JSON carrying a usable token.

    Accepts both agy token shapes: the OAuth fields flat at the top level
    (macOS) or nested under a ``token`` object (Linux).

    :param path: Path to a candidate credential file.
    :returns: ``True`` when *path* reads as a JSON object with a non-empty
        ``access_token`` / ``refresh_token`` string (flat or under ``token``);
        ``False`` when missing, unreadable, non-UTF-8, not JSON, not an object,
        or token-less.
    """
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        # OSError: missing / unreadable file. UnicodeDecodeError: the file
        # exists but holds non-UTF-8 bytes (a corrupt creds file) — treat it as
        # "no usable credential" rather than letting the decode crash.
        return False
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return False
    if not isinstance(data, dict):
        return False
    # macOS stores the OAuth fields flat; Linux nests them under ``token``.
    nested = data.get("token")
    sources = [data, nested] if isinstance(nested, dict) else [data]
    for source in sources:
        for field in _OAUTH_CRED_FIELDS:
            value = source.get(field)
            if isinstance(value, str) and value.strip():
                return True
    return False


def _parse_busctl_locked(output: str) -> bool | None:
    """Parse ``busctl get-property`` output for a boolean property.

    :param output: busctl stdout, e.g. ``"b false\\n"``.
    :returns: The boolean value, or ``None`` when *output* is not a ``b`` value.
    """
    parts = output.split()
    if len(parts) != 2 or parts[0] != "b" or parts[1] not in ("true", "false"):
        return None
    return parts[1] == "true"


def _secret_service_locked() -> bool | None:
    """Return whether the Secret Service default collection is locked.

    :returns: ``True`` when busctl reports ``Locked`` as ``b true``, ``False``
        for ``b false``, and ``None`` when the state is unknown: busctl is
        missing, times out, exits non-zero, or prints anything else.
    """
    try:
        result = subprocess.run(
            _SECRET_SERVICE_LOCKED_ARGV,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=_SECRET_SERVICE_CHECK_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return _parse_busctl_locked(result.stdout)


def _linux_keyring_locked_reason() -> str | None:
    """Return why agy must not be launched on this platform, or ``None``.

    :returns: :data:`AGY_KEYRING_LOCKED_REASON` on Linux when the default
        keyring collection is locked, :data:`AGY_KEYRING_UNREADABLE_REASON`
        when its lock state cannot be read, and ``None`` otherwise.
    """
    if not sys.platform.startswith("linux"):
        return None
    locked = _secret_service_locked()
    if locked is False:
        return None
    return AGY_KEYRING_LOCKED_REASON if locked else AGY_KEYRING_UNREADABLE_REASON


def agy_keyring_locked_reason() -> str | None:
    """Return why an automatic agy launch must wait for the keyring, or ``None``.

    An API key or a token file makes the keyring irrelevant, so those return
    ``None`` without checking it. Never cached: each call re-reads the lock state.

    :returns: :data:`AGY_KEYRING_LOCKED_REASON` or
        :data:`AGY_KEYRING_UNREADABLE_REASON` when agy would depend on a locked
        or unreadable Linux keyring; ``None`` when launching is safe.
    """
    api_key = os.environ.get(_GEMINI_API_KEY_ENV)
    if api_key is not None and api_key.strip():
        return None
    if any(_file_carries_token(path) for path in GEMINI_OAUTH_CRED_PATHS):
        return None
    return _linux_keyring_locked_reason()


# The keyring blocks recorded by the evaluation running in this context, or
# ``None`` outside an :func:`agy_keyring_block_scope`. See that function.
_KEYRING_BLOCKS: ContextVar[list[str] | None] = ContextVar("agy_keyring_blocks", default=None)


@contextmanager
def agy_keyring_block_scope() -> Iterator[list[str]]:
    """Collect each keyring block that gates inside one evaluation.

    While the scope is active, every :func:`agy_probe_blocked_reason` that
    returns a blocking reason appends it to the yielded list. A caller that
    caches a verdict checks the list: a verdict computed while agy was blocked
    must not be cached, because unlocking the keyring changes no binary. The
    list lives in a :class:`~contextvars.ContextVar`, so it is visible only to
    calls made synchronously in this context. Calls outside a scope record
    nothing, and a scope opened inside another starts with an empty list.

    :yields: The list that receives each blocking reason, in call order.
    """
    blocks: list[str] = []
    token = _KEYRING_BLOCKS.set(blocks)
    try:
        yield blocks
    finally:
        _KEYRING_BLOCKS.reset(token)


def agy_probe_blocked_reason() -> str | None:
    """Return why no automatic ``agy`` probe may run now, or ``None``.

    Like :func:`agy_keyring_locked_reason`, but a configured Gemini key also
    skips the check: agy then launches without the keyring, as in
    :func:`~omnigent.harnesses.antigravity_native.launch.resolve_native_antigravity_launch`.
    Never cached. A blocking reason is also recorded in the enclosing
    :func:`agy_keyring_block_scope`, if there is one.

    :returns: :data:`AGY_KEYRING_LOCKED_REASON` or
        :data:`AGY_KEYRING_UNREADABLE_REASON` when agy would depend on a locked
        or unreadable Linux keyring; ``None`` when running agy is safe.
    """
    from omnigent.errors import OmnigentError
    from omnigent.harnesses.antigravity_native.credentials import resolve_antigravity_credentials

    try:
        if resolve_antigravity_credentials() is not None:
            return None
    except (OmnigentError, OSError, ValueError):
        pass
    reason = agy_keyring_locked_reason()
    if reason is not None:
        blocks = _KEYRING_BLOCKS.get()
        if blocks is not None:
            blocks.append(reason)
    return reason


def gemini_auth_has_credential(creds_path: Path | None = None) -> bool:
    """Return whether ``agy`` has a usable API key or OAuth login.

    First accepts a non-empty ambient ``GEMINI_API_KEY``. With *creds_path*
    unset, checks every known platform location
    (:data:`GEMINI_OAUTH_CRED_PATHS`) and returns ``True`` if any carries a
    usable token — so a logged-in user is recognized on both macOS
    (``oauth_creds.json``) and Linux
    (``antigravity-cli/antigravity-oauth-token``). When no file carries a token,
    falls back to asking the CLI itself via a bounded, non-interactive
    ``agy models`` probe, which also detects credentials in the OS keyring.
    With *creds_path* set, checks only that file — the caller named the signal
    it wants, so no CLI fallback runs.

    A file counts as a completed login when it parses as a JSON object with a
    non-empty ``access_token`` / ``refresh_token`` string, flat or nested under
    ``token``. The file check cannot detect server-side revocation; the
    CLI fallback can.

    Never raises — an unreadable file or home directory, a missing ``agy``
    binary, and a hung or failing ``agy models`` all read as ``False``.

    :param creds_path: A specific credential file to check; ``None`` checks all
        of :data:`GEMINI_OAUTH_CRED_PATHS`, then the CLI fallback.
    :returns: ``True`` when a usable Gemini credential is present — an ambient
        API key, a token file on any platform, or a keyring credential seen
        through the CLI fallback. ``False`` when none is available.
    """
    api_key = os.environ.get(_GEMINI_API_KEY_ENV)
    if api_key is not None and api_key.strip():
        return True
    paths = (creds_path,) if creds_path is not None else GEMINI_OAUTH_CRED_PATHS
    if any(_file_carries_token(path) for path in paths):
        return True
    if creds_path is not None:
        return False
    locked_reason = _linux_keyring_locked_reason()
    if locked_reason is not None:
        _logger.warning("Skipping the agy login probe: %s", locked_reason)
        return False
    # Modern agy can keep OAuth solely in the OS keyring on any platform.
    # Ask its status command rather than inferring login from settings files.
    try:
        return harness_install.harness_cli_logged_in(
            GEMINI_FAMILY, timeout=harness_install.READINESS_CLI_PROBE_TIMEOUT_S
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        # Readiness must never raise: a probe that cannot run is "no credential".
        return False


def gemini_login_detected() -> bool:
    """Return whether a usable ``agy`` credential is present on this machine.

    Thin wrapper over :func:`gemini_auth_has_credential` across all known
    platform locations (:data:`GEMINI_OAUTH_CRED_PATHS`). Used by the readiness
    layer to check whether the ``antigravity-native`` harness has a Gemini API
    key or Google subscription credential. This is a hard launch gate — a wrong
    ``True`` lets a runner spawn that dies on its first turn — so the signal has
    to prove a credential rather than merely suggest one.

    :returns: ``True`` when ``GEMINI_API_KEY`` is non-empty, a token file
        (macOS ``~/.gemini/oauth_creds.json``, Linux
        ``~/.gemini/antigravity-cli/antigravity-oauth-token``) carries a
        usable credential, or ``agy models`` reports a signed-in CLI (including
        OS keyring credentials); ``False`` otherwise.
    """
    return gemini_auth_has_credential()
