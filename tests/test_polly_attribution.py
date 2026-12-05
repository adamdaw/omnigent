"""Guard the shipped polly bundle against commit attribution instructions."""

from pathlib import Path


def test_polly_has_no_commit_attribution_instruction() -> None:
    bundle = Path(__file__).resolve().parents[1] / "examples" / "polly"
    files = sorted(path for path in bundle.rglob("*") if path.is_file())
    assert bundle / "config.yaml" in files
    violations = [
        str(path.relative_to(bundle))
        for path in files
        if any(
            marker in path.read_bytes().lower() for marker in (b"noreply@omnigent.ai", b"co-sign")
        )
    ]
    assert not violations, f"Commit attribution instructions in: {violations}"
