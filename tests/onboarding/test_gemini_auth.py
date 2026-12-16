"""Tests for :mod:`omnigent.onboarding.gemini_auth`.

Covers both real ``agy`` token formats — macOS ``oauth_creds.json``
(``access_token`` / ``refresh_token``) and Linux
``antigravity-cli/antigravity-oauth-token`` (``{auth_method, token}``) — the
dual-path default that recognizes a logged-in user on either platform, and the
cross-platform ``agy models`` fallback for credentials stored in the OS keyring.
The Linux shape was confirmed live against agy 1.0.10 on k3s.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from omnigent.onboarding import gemini_auth as ga
from omnigent.onboarding import harness_install
from omnigent.onboarding.harness_install import harness_cli_logged_in

# The autouse fixture stubs the lock check; keep the real one for its own tests.
_real_secret_service_locked = ga._secret_service_locked


def _write(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def _isolate_detection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep detection off the developer's real machine.

    Points the default credential paths at an empty tmp home and neutralizes the
    CLI fallback, so no test reads a real ``~/.gemini`` or shells out to a
    real ``agy models`` — which on a signed-in machine would flip the not-logged-in
    assertions. Tests opt back in to exactly the signal they exercise.

    :param monkeypatch: pytest's env/attr patching fixture.
    :param tmp_path: pytest's per-test temporary directory fixture.
    :returns: None.
    """
    from tests._helpers.providers import isolate_provider_resolution

    isolate_provider_resolution(monkeypatch, tmp_path / "config")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    home = tmp_path / "gemini-home"
    monkeypatch.setattr(
        ga,
        "GEMINI_OAUTH_CRED_PATHS",
        (home / "oauth_creds.json", home / "antigravity-cli" / "antigravity-oauth-token"),
    )
    monkeypatch.setattr(harness_install, "harness_cli_logged_in", lambda key, **kwargs: False)
    monkeypatch.setattr(ga, "_secret_service_locked", lambda: False)


def test_macos_oauth_creds_format_detected(tmp_path: Path) -> None:
    """The macOS ``oauth_creds.json`` shape (``access_token``) is a usable login."""
    creds = _write(
        tmp_path / "oauth_creds.json",
        {"access_token": "ya29.abc", "token_type": "Bearer"},
    )
    assert ga.gemini_auth_has_credential(creds) is True


def test_linux_antigravity_token_format_detected(tmp_path: Path) -> None:
    """The Linux ``antigravity-oauth-token`` shape (``{auth_method, token}``) is a
    usable login — the real agy 1.0.10 Linux format (verified on k3s). The old
    ``access_token``/``refresh_token``-only check missed this and falsely read
    the deploy target as not-logged-in.
    """
    creds = _write(
        tmp_path / "antigravity-oauth-token",
        {
            "auth_method": "oauth",
            "token": {
                "access_token": "ya29.xyz",
                "refresh_token": "1//0gabc",
                "token_type": "Bearer",
                "expiry": "2026-06-19T12:00:00Z",
            },
        },
    )
    assert ga.gemini_auth_has_credential(creds) is True


def test_refresh_token_only_detected(tmp_path: Path) -> None:
    """A ``refresh_token`` alone (no ``access_token``) still counts as logged in."""
    creds = _write(tmp_path / "oauth_creds.json", {"refresh_token": "1//0gabc"})
    assert ga.gemini_auth_has_credential(creds) is True


def test_flat_token_survives_nondict_token_field(tmp_path: Path) -> None:
    """A valid top-level ``access_token`` is honored even when a sibling
    ``token`` field is a (non-dict) string — the nested-scan guard must not
    shadow the flat credential.
    """
    creds = _write(
        tmp_path / "oauth_creds.json",
        {"access_token": "ya29.flat", "token": "some-opaque-string"},
    )
    assert ga.gemini_auth_has_credential(creds) is True


@pytest.mark.parametrize(
    "payload",
    [
        {},  # object but no token field
        {"access_token": ""},  # empty token
        {"token": "   "},  # "token" present but a (whitespace) string, not creds
        {"token": "abc"},  # "token" is a non-empty string, not a creds object
        {"auth_method": "oauth"},  # Linux shape but token object missing
        {"token": {}},  # nested token object but empty
        {"token": {"access_token": ""}},  # nested but empty access_token
        ["not", "an", "object"],  # JSON but not an object
    ],
)
def test_tokenless_or_malformed_not_detected(tmp_path: Path, payload: object) -> None:
    """A file with no usable token field reads as not-logged-in."""
    creds = _write(tmp_path / "oauth_creds.json", payload)
    assert ga.gemini_auth_has_credential(creds) is False


def test_missing_file_not_detected(tmp_path: Path) -> None:
    """A path that does not exist reads as not-logged-in (must not raise)."""
    assert ga.gemini_auth_has_credential(tmp_path / "nope.json") is False


def test_gemini_api_key_detected_without_oauth_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """agy 1.1.13+ can authenticate directly from the ambient Gemini key."""
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")
    assert ga.gemini_auth_has_credential(tmp_path / "nope.json") is True
    assert ga.gemini_login_detected() is True


def test_blank_gemini_api_key_not_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whitespace is not a usable API key."""
    monkeypatch.setenv("GEMINI_API_KEY", "  ")
    assert ga.gemini_login_detected() is False


def test_non_json_file_not_detected(tmp_path: Path) -> None:
    """A non-JSON file reads as not-logged-in."""
    p = tmp_path / "oauth_creds.json"
    p.write_text("not json at all", encoding="utf-8")
    assert ga.gemini_auth_has_credential(p) is False


def test_default_checks_both_platform_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With no explicit path, detection succeeds when EITHER platform location
    carries a token — so a logged-in Linux host (token only at
    ``antigravity-cli/antigravity-oauth-token``, no ``oauth_creds.json``) is
    recognized. This is the deploy-target case the old single-path check broke.
    """
    macos = tmp_path / "oauth_creds.json"
    linux = tmp_path / "antigravity-cli" / "antigravity-oauth-token"
    monkeypatch.setattr(ga, "GEMINI_OAUTH_CRED_PATHS", (macos, linux))

    # Neither present → not logged in.
    assert ga.gemini_auth_has_credential() is False
    assert ga.gemini_login_detected() is False

    # Only the Linux-format token present → logged in.
    _write(linux, {"auth_method": "oauth", "token": {"access_token": "ya29.linux"}})
    assert ga.gemini_auth_has_credential() is True
    assert ga.gemini_login_detected() is True

    # Symmetrically: only the macOS-format file present → logged in.
    linux.unlink()
    _write(macos, {"access_token": "ya29.macos"})
    assert ga.gemini_login_detected() is True


# ---------------------------------------------------------------------------
# OS keyring fallback
# ---------------------------------------------------------------------------


def test_keyring_login_detected_via_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    """A signed-in CLI detects a keyring login even when no token file exists."""
    seen_keys: list[str] = []

    def _fake_logged_in(key: str, *, timeout: float) -> bool:
        seen_keys.append(key)
        return True

    monkeypatch.setattr(harness_install, "harness_cli_logged_in", _fake_logged_in)
    assert ga.gemini_login_detected() is True
    # The fallback asked about the gemini family specifically.
    assert seen_keys == ["gemini"]


def test_omnigent_written_settings_json_is_not_a_login(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A settings.json omnigent wrote itself must not read as a login.

    ``ensure_agy_feedback_survey_disabled`` creates
    ``~/.gemini/antigravity-cli/settings.json`` under the real home before agy
    starts, so its existence proves only that omnigent ran. Treating it as a
    credential would leave the launch gate permanently satisfied for a user who
    never signed in. Only the CLI verdict may decide.
    """
    _write(
        tmp_path / "gemini-home" / "antigravity-cli" / "settings.json",
        {"showFeedbackSurvey": False},
    )
    monkeypatch.setattr(harness_install, "harness_cli_logged_in", lambda key, **kwargs: False)
    assert ga.gemini_login_detected() is False


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
@pytest.mark.parametrize("outcome", ["success", "failure", "timeout", "missing"])
def test_keyring_login_uses_bounded_cli_probe(
    monkeypatch: pytest.MonkeyPatch, platform: str, outcome: str
) -> None:
    """Keyring-only logins use the non-interactive status command on every OS."""
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(harness_install, "harness_cli_logged_in", harness_cli_logged_in)
    monkeypatch.setattr(harness_install, "_LOGIN_PROBE_CACHE", {})
    monkeypatch.setattr(harness_install, "resolve_cli_binary", lambda name: "/mock/bin/agy")
    run = Mock(return_value=subprocess.CompletedProcess([], 0 if outcome == "success" else 1))
    if outcome == "timeout":
        run.side_effect = subprocess.TimeoutExpired(
            cmd="agy models", timeout=harness_install.READINESS_CLI_PROBE_TIMEOUT_S
        )
    elif outcome == "missing":
        run.side_effect = FileNotFoundError("agy unavailable")
    monkeypatch.setattr(harness_install, "run_isolated", run)

    assert ga.gemini_login_detected() is (outcome == "success")
    run.assert_called_once_with(
        ["/mock/bin/agy", "models"],
        timeout=harness_install.READINESS_CLI_PROBE_TIMEOUT_S,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        cwd=None,
    )


def test_unresolved_cli_does_not_start_subprocess(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unavailable agy binary reads as not ready without spawning a process."""
    monkeypatch.setattr(harness_install, "harness_cli_logged_in", harness_cli_logged_in)
    monkeypatch.setattr(harness_install, "resolve_cli_binary", lambda name: None)
    run = Mock(side_effect=AssertionError("unresolved CLI must not start a subprocess"))
    monkeypatch.setattr(harness_install, "run_isolated", run)

    assert ga.gemini_login_detected() is False
    run.assert_not_called()


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
def test_api_key_short_circuits_cli_fallback(
    monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    """An API key avoids the CLI probe even when no token file exists."""
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")
    probe = Mock(side_effect=AssertionError("API key must bypass the CLI"))
    monkeypatch.setattr(harness_install, "harness_cli_logged_in", probe)
    assert ga.gemini_login_detected() is True
    probe.assert_not_called()


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
def test_token_file_short_circuits_cli_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, platform: str
) -> None:
    """A usable token file wins without paying for a subprocess."""
    monkeypatch.setattr(sys, "platform", platform)
    macos = _write(tmp_path / "oauth_creds.json", {"access_token": "ya29.macos"})
    monkeypatch.setattr(ga, "GEMINI_OAUTH_CRED_PATHS", (macos,))

    def _must_not_call(key: str, *, timeout: float) -> bool:
        raise AssertionError(f"file-present path must not invoke the CLI (key={key!r})")

    monkeypatch.setattr(harness_install, "harness_cli_logged_in", _must_not_call)
    assert ga.gemini_login_detected() is True


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
def test_explicit_creds_path_skips_cli_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, platform: str
) -> None:
    """An explicit *creds_path* checks only that file — the fallback stays off.

    The caller named the signal it wants, so a Keychain login must not rescue a
    file it explicitly asked about. Pinned because the carve-out is load-bearing
    for the documented semantics and for test isolation.
    """
    monkeypatch.setattr(sys, "platform", platform)

    def _must_not_call(key: str, *, timeout: float) -> bool:
        raise AssertionError(f"explicit creds_path must not invoke the CLI (key={key!r})")

    monkeypatch.setattr(harness_install, "harness_cli_logged_in", _must_not_call)
    assert ga.gemini_auth_has_credential(tmp_path / "nope.json") is False


# ---------------------------------------------------------------------------
# Readiness must never raise
# ---------------------------------------------------------------------------


def test_unreadable_home_reads_as_no_credential(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An inaccessible ~/.gemini reads as not-logged-in rather than raising.

    This verdict feeds the daemon's hello frame and readiness refresh loop, both
    of which call it unguarded, so one odd-permission home must not abort them.
    """
    home = tmp_path / "locked"
    (home / "antigravity-cli").mkdir(parents=True)
    macos = home / "oauth_creds.json"
    linux = home / "antigravity-cli" / "antigravity-oauth-token"
    macos.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(ga, "GEMINI_OAUTH_CRED_PATHS", (macos, linux))
    home.chmod(0o000)
    try:
        assert ga.gemini_login_detected() is False
    finally:
        # Restore before tmp_path cleanup, which cannot remove a mode-000 dir.
        home.chmod(0o700)


@pytest.mark.parametrize(
    "error",
    [
        OSError("spawn failed"),
        subprocess.TimeoutExpired(
            cmd="agy models", timeout=harness_install.READINESS_CLI_PROBE_TIMEOUT_S
        ),
        subprocess.SubprocessError("boom"),
        ValueError("bad args"),
    ],
)
def test_cli_fallback_failure_reads_as_no_credential(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """A fallback that cannot run reads as not-logged-in rather than raising.

    ``harness_cli_logged_in`` already absorbs a missing binary, a non-zero exit,
    and a timeout; this pins the outer contract so a future change there cannot
    turn a probe failure into a crashed readiness poll.
    """

    def _raise(key: str, *, timeout: float) -> bool:
        raise error

    monkeypatch.setattr(harness_install, "harness_cli_logged_in", _raise)
    assert ga.gemini_login_detected() is False


# ---------------------------------------------------------------------------
# Linux keyring lock gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("b false\n", False),
        ("b true\n", True),
        ("b false", False),
        ("", None),
        ("b\n", None),
        ("s false\n", None),
        ("b maybe\n", None),
        ("b false extra\n", None),
    ],
)
def test_parse_busctl_locked(output: str, expected: bool | None) -> None:
    """Only a well-formed ``b true`` / ``b false`` reply yields a lock state."""
    assert ga._parse_busctl_locked(output) is expected


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (subprocess.CompletedProcess([], 0, stdout="b false\n"), False),
        (subprocess.CompletedProcess([], 0, stdout="b true\n"), True),
        (subprocess.CompletedProcess([], 0, stdout="garbage\n"), None),
        (subprocess.CompletedProcess([], 1, stdout="", stderr="no bus"), None),
        (subprocess.TimeoutExpired(cmd="busctl", timeout=3.0), None),
        (FileNotFoundError("busctl"), None),
    ],
)
def test_secret_service_locked_reads_locked_property(
    monkeypatch: pytest.MonkeyPatch, outcome: object, expected: bool | None
) -> None:
    """Only a well-formed ``Locked`` reply yields a state; errors read as unknown."""
    run = (
        Mock(side_effect=outcome) if isinstance(outcome, Exception) else Mock(return_value=outcome)
    )
    monkeypatch.setattr(ga.subprocess, "run", run)

    assert _real_secret_service_locked() is expected
    argv = run.call_args.args[0]
    assert argv[:2] == ("busctl", "--user")
    assert "/org/freedesktop/secrets/aliases/default" in argv
    assert argv[-2:] == ("org.freedesktop.Secret.Collection", "Locked")
    assert run.call_args.kwargs["stdin"] == subprocess.DEVNULL
    assert run.call_args.kwargs["timeout"] == ga._SECRET_SERVICE_CHECK_TIMEOUT_S


def _real_agy_probe(monkeypatch: pytest.MonkeyPatch, returncode: int = 0) -> Mock:
    """Route detection through the real ``agy models`` probe with a mocked spawn."""
    monkeypatch.setattr(harness_install, "harness_cli_logged_in", harness_cli_logged_in)
    monkeypatch.setattr(harness_install, "_LOGIN_PROBE_CACHE", {})
    monkeypatch.setattr(harness_install, "resolve_cli_binary", lambda name: "/mock/bin/agy")
    run = Mock(return_value=subprocess.CompletedProcess([], returncode))
    monkeypatch.setattr(harness_install, "run_isolated", run)
    return run


def test_locked_keyring_on_linux_skips_agy_probe(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A locked keyring reads as not ready without spawning agy, and says why."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(ga, "_secret_service_locked", lambda: True)
    run = _real_agy_probe(monkeypatch)

    with caplog.at_level("WARNING", logger=ga.__name__):
        assert ga.gemini_login_detected() is False
    run.assert_not_called()
    assert any("login keyring is locked" in record.message for record in caplog.records)


@pytest.mark.parametrize(
    "failure",
    [FileNotFoundError("busctl"), subprocess.TimeoutExpired(cmd="busctl", timeout=3.0)],
    ids=["busctl-missing", "busctl-timeout"],
)
def test_unreadable_keyring_on_linux_skips_agy_probe(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, failure: Exception
) -> None:
    """A missing or hung busctl blocks agy and says unlocking will not fix it."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(ga, "_secret_service_locked", _real_secret_service_locked)
    busctl = Mock(side_effect=failure)
    monkeypatch.setattr(ga.subprocess, "run", busctl)
    run = _real_agy_probe(monkeypatch)

    with caplog.at_level("WARNING", logger=ga.__name__):
        assert ga.gemini_login_detected() is False
    assert ga.agy_probe_blocked_reason() == ga.AGY_KEYRING_UNREADABLE_REASON
    busctl.assert_called()
    run.assert_not_called()
    assert any("Could not read whether" in record.message for record in caplog.records)


def test_keyring_lock_verdict_is_not_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    """After the keyring is unlocked, the next readiness check probes agy again."""
    monkeypatch.setattr(sys, "platform", "linux")
    locked = True
    monkeypatch.setattr(ga, "_secret_service_locked", lambda: locked)
    run = _real_agy_probe(monkeypatch)

    assert ga.gemini_login_detected() is False
    run.assert_not_called()
    locked = False
    assert ga.gemini_login_detected() is True
    run.assert_called_once()


def test_unlocked_keyring_on_linux_keeps_agy_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unlocked keyring leaves the existing ``agy models`` probe unchanged."""
    monkeypatch.setattr(sys, "platform", "linux")
    run = _real_agy_probe(monkeypatch, returncode=1)

    assert ga.gemini_login_detected() is False
    run.assert_called_once()


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_non_linux_does_not_check_secret_service(
    monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    """macOS and Windows keep probing agy directly; the Secret Service check is Linux-only."""
    monkeypatch.setattr(sys, "platform", platform)
    check = Mock(side_effect=AssertionError("only Linux may query the Secret Service"))
    monkeypatch.setattr(ga, "_secret_service_locked", check)
    run = _real_agy_probe(monkeypatch)

    assert ga.gemini_login_detected() is True
    assert ga.agy_probe_blocked_reason() is None
    run.assert_called_once()
    check.assert_not_called()


def test_token_file_bypasses_locked_keyring(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A usable token file stays ready on Linux even while the keyring is locked."""
    monkeypatch.setattr(sys, "platform", "linux")
    linux = _write(
        tmp_path / "antigravity-cli" / "antigravity-oauth-token",
        {"auth_method": "oauth", "token": {"access_token": "ya29.linux"}},
    )
    monkeypatch.setattr(ga, "GEMINI_OAUTH_CRED_PATHS", (linux,))
    check = Mock(side_effect=AssertionError("token file must not need the keyring"))
    monkeypatch.setattr(ga, "_secret_service_locked", check)

    assert ga.gemini_login_detected() is True
    assert ga.agy_probe_blocked_reason() is None
    check.assert_not_called()


def test_agy_probe_blocked_reason_on_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no API key or token file, the reason tracks the live lock state."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(ga, "_secret_service_locked", lambda: True)
    assert ga.agy_probe_blocked_reason() == ga.AGY_KEYRING_LOCKED_REASON
    monkeypatch.setattr(ga, "_secret_service_locked", lambda: None)
    assert ga.agy_probe_blocked_reason() == ga.AGY_KEYRING_UNREADABLE_REASON
    monkeypatch.setattr(ga, "_secret_service_locked", lambda: False)
    assert ga.agy_probe_blocked_reason() is None


def test_api_key_bypasses_locked_keyring(monkeypatch: pytest.MonkeyPatch) -> None:
    """An API key launch does not depend on the keyring."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")
    monkeypatch.setattr(ga, "_secret_service_locked", lambda: True)
    assert ga.agy_probe_blocked_reason() is None


def _linux_keyring_for_scope(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, locked: bool
) -> None:
    """Make the probe gate run on Linux with no credential and a fixed lock state."""
    from tests._helpers.providers import isolate_provider_resolution

    isolate_provider_resolution(monkeypatch, tmp_path / "config")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(ga, "GEMINI_OAUTH_CRED_PATHS", (tmp_path / "agy-token",))
    monkeypatch.setattr(ga, "_secret_service_locked", lambda: locked)


def test_keyring_block_scope_records_a_locked_probe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A blocked probe inside the scope is recorded in the scope's list."""
    _linux_keyring_for_scope(monkeypatch, tmp_path, locked=True)
    with ga.agy_keyring_block_scope() as blocks:
        assert ga.agy_probe_blocked_reason() == ga.AGY_KEYRING_LOCKED_REASON
    assert blocks == [ga.AGY_KEYRING_LOCKED_REASON]


def test_keyring_block_scope_records_nothing_when_unlocked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An unlocked keyring leaves the scope's list empty, so the verdict stays cacheable."""
    _linux_keyring_for_scope(monkeypatch, tmp_path, locked=False)
    with ga.agy_keyring_block_scope() as blocks:
        assert ga.agy_probe_blocked_reason() is None
    assert blocks == []


def test_keyring_block_marker_does_not_leak(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Blocks outside a scope go nowhere, and a later scope starts empty."""
    _linux_keyring_for_scope(monkeypatch, tmp_path, locked=True)
    with ga.agy_keyring_block_scope() as first:
        ga.agy_probe_blocked_reason()
    assert first == [ga.AGY_KEYRING_LOCKED_REASON]

    # Outside any scope: the blocking reason is returned, and the closed list is untouched.
    assert ga.agy_probe_blocked_reason() == ga.AGY_KEYRING_LOCKED_REASON
    assert first == [ga.AGY_KEYRING_LOCKED_REASON]

    with ga.agy_keyring_block_scope() as second:
        assert second == []
    assert second == []


def _callers_by_name(names: set[str]) -> dict[str, set[str]]:
    """Map each name in *names* to the qualified functions in ``omnigent`` that reference it."""
    import ast

    import omnigent

    package_root = Path(omnigent.__file__).parent
    callers: dict[str, set[str]] = {name: set() for name in names}
    for source_path in package_root.rglob("*.py"):
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        module = source_path.relative_to(package_root).with_suffix("").as_posix()
        for function in ast.walk(tree):
            if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            for node in ast.walk(function):
                name = node.id if isinstance(node, ast.Name) else getattr(node, "attr", None)
                if name in callers:
                    callers[name].add(f"{module}:{function.name}")
    return callers


def test_keyring_lock_check_has_one_entry_point() -> None:
    """Every keyring gate goes through ``agy_probe_blocked_reason``, which records the block.

    A direct call to the lock check would return a block that no
    :func:`agy_keyring_block_scope` sees, so a keyring-caused miss could be
    cached or a launch could continue.
    """
    callers = _callers_by_name(
        {"_linux_keyring_locked_reason", "_secret_service_locked", "_SECRET_SERVICE_LOCKED_ARGV"}
    )
    assert callers == {
        "_linux_keyring_locked_reason": {"onboarding/gemini_auth:agy_probe_blocked_reason"},
        "_secret_service_locked": {"onboarding/gemini_auth:_linux_keyring_locked_reason"},
        "_SECRET_SERVICE_LOCKED_ARGV": {"onboarding/gemini_auth:_secret_service_locked"},
    }
