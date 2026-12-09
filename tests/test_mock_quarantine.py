"""Mock presentation data must never leave presentation/mock/ (CLAUDE.md, 'Mock data' rule)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOCK_DIR = ROOT / "presentation" / "mock"
LEAK = re.compile(r"\[MOCK:|presentation/mock")
# Places where results are stated: nothing mock may appear here.
GUARDED = ["writeup", "experiments", "results", "analysis", "src", "presentation"]


def test_mock_values_stay_in_quarantine():
    leaks = []
    for d in GUARDED:
        for p in (ROOT / d).rglob("*"):
            if not p.is_file() or MOCK_DIR in p.parents or p.suffix not in {".md", ".py", ".txt", ".html", ".json", ".jsonl", ".svg", ".tex"}:
                continue
            if LEAK.search(p.read_text(errors="ignore")):
                leaks.append(str(p.relative_to(ROOT)))
    assert not leaks, f"mock material referenced outside presentation/mock/: {leaks}"


def test_mock_folder_is_labelled():
    if MOCK_DIR.exists():
        for p in MOCK_DIR.glob("*.md"):
            assert "MOCK" in p.read_text().splitlines()[0], f"{p.name}: first line must say MOCK"
