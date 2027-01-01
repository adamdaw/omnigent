"""Record every subprocess an agy readiness or launch check would spawn."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

import omnigent.onboarding.gemini_auth as gemini_auth
import omnigent.onboarding.harness_install as harness_install
from omnigent.onboarding.provider_config import GEMINI_FAMILY
from tests._helpers.providers import isolate_provider_resolution

# Captured at import, before any test stubs the seams, so they can be restored.
_REAL_SECRET_SERVICE_LOCKED = gemini_auth._secret_service_locked
_REAL_HARNESS_CLI_LOGGED_IN = harness_install.harness_cli_logged_in

BUSCTL_LOCKED = subprocess.CompletedProcess(args=[], returncode=0, stdout="b true\n")
BUSCTL_UNLOCKED = subprocess.CompletedProcess(args=[], returncode=0, stdout="b false\n")


class AgySpawnRecorder:
    """Every recorded argv, plus the outcome the next ``busctl`` call gets.

    :ivar calls: Argv of each recorded subprocess, in call order.
    :ivar busctl_outcome: A :class:`subprocess.CompletedProcess` to return, or an
        exception to raise; set it between calls to model an unlock.
    """

    def __init__(self, busctl_outcome: object) -> None:
        self.calls: list[list[str]] = []
        self.busctl_outcome = busctl_outcome

    def agy_calls(self) -> list[list[str]]:
        """Return the recorded calls that executed the agy binary."""
        return [argv for argv in self.calls if Path(argv[0]).name == "agy"]

    def busctl_calls(self) -> list[list[str]]:
        """Return the recorded ``busctl`` calls."""
        return [argv for argv in self.calls if argv[0] == "busctl"]


def stub_agy_keyring_state(monkeypatch: pytest.MonkeyPatch, locked: bool | None) -> None:
    """Report the Linux login keyring state without running ``busctl``.

    Stubs the one seam every agy keyring gate reads, so tests neither depend on
    nor touch the real keyring. ``None`` is the "cannot read" verdict, which is
    what a CI runner with no session bus reports.

    :param locked: ``True`` for locked, ``False`` for unlocked, ``None`` for unknown.
    """
    monkeypatch.setattr(gemini_auth, "_secret_service_locked", lambda: locked)


def stub_agy_keyring_unlocked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report the Linux login keyring as unlocked without running ``busctl``."""
    stub_agy_keyring_state(monkeypatch, False)


def stub_agy_login_probe(monkeypatch: pytest.MonkeyPatch, *, logged_in: bool = True) -> None:
    """Answer the agy login probe without spawning ``agy models``.

    Replaces :func:`harness_install.harness_cli_logged_in` for the Antigravity
    family only; every other family keeps the real probe. Without this stub, a
    cold login cache makes the credential gate run the installed agy on its own,
    and that touches the real keyring and agy state. :func:`record_agy_keyring_spawns`
    restores the real probe.

    :param logged_in: The verdict for the Antigravity family, e.g. ``False``
        for a machine that has never signed in to agy.
    """

    def _probe(key: str, timeout: float = harness_install._DEFAULT_CLI_PROBE_TIMEOUT_S) -> bool:
        if key == GEMINI_FAMILY:
            return logged_in
        return _REAL_HARNESS_CLI_LOGGED_IN(key, timeout=timeout)

    monkeypatch.setattr(harness_install, "harness_cli_logged_in", _probe)


def record_agy_keyring_spawns(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    busctl_outcome: object,
    *,
    signed_in: bool = True,
    version: str = "9.9.9",
) -> AgySpawnRecorder:
    """Run the real agy keyring gate on Linux with every subprocess recorded.

    Nothing real is spawned. ``agy`` resolves to ``/usr/bin/agy``, reports a
    supported version and a signed-in ``agy models``; ``busctl`` answers with
    the recorder's current outcome, even after :func:`stub_agy_keyring_unlocked`.
    No Gemini key, provider or token file is
    visible, and the agy version and login probe caches start cold. It restores
    the real keyring and login-probe seams, which the autouse stubs in the agy
    modules replace, so the gate runs for real against the recorder.

    :param busctl_outcome: The first ``busctl`` outcome, e.g. :data:`BUSCTL_LOCKED`.
    :param signed_in: ``False`` makes ``agy models`` exit 1, i.e. not logged in.
    :param version: The version ``agy --version`` reports.
    :returns: The recorder; assert on its calls.
    """
    import sys

    import omnigent.onboarding.harness_install as harness_install

    isolate_provider_resolution(monkeypatch, tmp_path / "config")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        gemini_auth,
        "GEMINI_OAUTH_CRED_PATHS",
        (tmp_path / "oauth_creds.json", tmp_path / "agy-token"),
    )
    monkeypatch.setattr(
        harness_install,
        "resolve_cli_binary",
        lambda name: "/usr/bin/agy" if name == "agy" else None,
    )
    monkeypatch.setattr(gemini_auth, "_secret_service_locked", _REAL_SECRET_SERVICE_LOCKED)
    monkeypatch.setattr(harness_install, "harness_cli_logged_in", _REAL_HARNESS_CLI_LOGGED_IN)
    monkeypatch.setattr(harness_install, "_VERSION_PROBE_CACHE", {})
    monkeypatch.setattr(harness_install, "_LOGIN_PROBE_CACHE", {})
    recorder = AgySpawnRecorder(busctl_outcome)

    def _recording_run(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        argv = list(argv)
        recorder.calls.append(argv)
        if argv[0] == "busctl":
            if isinstance(recorder.busctl_outcome, BaseException):
                raise recorder.busctl_outcome
            return recorder.busctl_outcome  # type: ignore[return-value]
        stdout = f"agy {version}\n" if argv[1:] == ["--version"] else ""
        returncode = 0 if signed_in or argv[1:] != ["models"] else 1
        return subprocess.CompletedProcess(
            args=argv, returncode=returncode, stdout=stdout, stderr=""
        )

    monkeypatch.setattr(harness_install, "run_isolated", _recording_run)
    monkeypatch.setattr(subprocess, "run", _recording_run)
    return recorder


def script_busctl_outcomes(
    monkeypatch: pytest.MonkeyPatch, recorder: AgySpawnRecorder, outcomes: list[object]
) -> None:
    """Answer successive ``busctl`` calls with *outcomes*, then with the last one.

    Call after :func:`record_agy_keyring_spawns`. Each ``busctl`` call gets the
    next outcome in order, so a test can model a lock state that changes
    between the gates of one evaluation.

    :param recorder: The recorder from :func:`record_agy_keyring_spawns`.
    :param outcomes: ``busctl`` outcomes in call order, e.g.
        ``[BUSCTL_UNLOCKED, BUSCTL_LOCKED]``.
    """
    recorded_run = subprocess.run
    remaining = list(outcomes)

    def _scripted_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if argv[0] == "busctl":
            recorder.busctl_outcome = remaining.pop(0) if len(remaining) > 1 else remaining[0]
        return recorded_run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", _scripted_run)
