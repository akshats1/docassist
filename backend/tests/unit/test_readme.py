"""The README is part of the product: key sections must exist and its relative links must point at real files."""

import re
from pathlib import Path

README = Path(__file__).resolve().parents[3] / "README.md"
SECTIONS = [
    "Why",
    "Features",
    "Architecture",
    "How it works",
    "Design decisions",
    "Run with Docker",
    "Tests and quality",
    "Deployment",
    "Security and reliability",
    "Cost",
    "API",
]


def test_readme_keeps_its_key_sections() -> None:
    headings = set(re.findall(r"^## (.+)$", README.read_text(), flags=re.MULTILINE))

    assert [s for s in SECTIONS if not any(h.startswith(s) for h in headings)] == []


def test_readme_relative_links_point_at_real_files() -> None:
    text = README.read_text()
    targets = re.findall(r"\]\(((?!https?:|#)[^)\s]+)\)", text) + re.findall(r'src="((?!https?:)[^"]+)"', text)

    assert [t for t in targets if not (README.parent / t.split("#")[0]).exists()] == []
