"""Static checks on the docs: links, the index, page shape and code markers.

``test_docs_examples.py`` runs the examples themselves.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from testkit.docs import REPO, Block, code_blocks, guide_pages

SECTIONS = ("## Example", "## Check it", "## What success looks like", "## Common errors")
ALLOWED_MARKERS = {
    "json": {"file", "fragment"},
    "python": {"file"},
    "bash": {"run", "not-run"},
    "sh": {"run", "not-run"},
}
PAGES = guide_pages()
# docs/contracts/ are internal design notes and are not checked.
MARKDOWN = [
    REPO / "README.md",
    REPO / "AGENTS.md",
    REPO / "docs" / "README.md",
    REPO / "docs" / "INTENT.md",
    REPO / "docs" / "RULES.md",
    *guide_pages(),
    *sorted((REPO / "docs" / "reference").glob("*.md")),
]


def _without_code(text: str) -> str:
    return re.sub(r"^\s*```.*?^\s*```\s*$", "", text, flags=re.M | re.S)


def _links(page: Path) -> list[str]:
    prose = re.sub(r"`[^`\n]*`", "", _without_code(page.read_text(encoding="utf-8")))
    return re.findall(r"\]\(([^()\s]+)\)", prose)


def _anchors(page: Path) -> set[str]:
    """Heading ids as GitHub makes them."""

    seen: dict[str, int] = {}
    anchors = set()
    for title in re.findall(r"^#{1,6} +(.*)$", _without_code(page.read_text("utf-8")), re.M):
        slug = re.sub(r"[^\w\- ]", "", title.strip().lower()).replace(" ", "-")
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        anchors.add(f"{slug}-{count}" if count else slug)
    return anchors


def test_the_guide_has_pages():
    assert PAGES


@pytest.mark.parametrize("page", MARKDOWN, ids=lambda page: str(page.relative_to(REPO)))
def test_links_resolve(page):
    broken = []
    for link in _links(page):
        if re.match(r"[a-z]+:", link):
            continue
        path, _, anchor = link.partition("#")
        target = (page.parent / path).resolve() if path else page
        if not target.exists():
            broken.append(f"{link}: no such file")
        elif anchor and target.suffix == ".md" and anchor not in _anchors(target):
            broken.append(f"{link}: no such heading")
    assert not broken, broken


def test_index_lists_every_guide_page():
    linked = {link.partition("#")[0] for link in _links(REPO / "docs" / "README.md")}
    missing = [page.name for page in PAGES if f"guide/{page.name}" not in linked]
    assert not missing, f"add these to the table in docs/README.md: {missing}"


@pytest.mark.parametrize("name", ["README.md", "AGENTS.md"])
def test_entry_points_link_to_the_index(name):
    assert "docs/README.md" in _links(REPO / name)


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_page_shape(page):
    headings = re.findall(r"^## .*$", _without_code(page.read_text("utf-8")), re.M)
    missing = [section for section in SECTIONS if section not in headings]
    assert not missing, f"{page.name} needs the headings {missing}"
    assert any(block.marker == "run" for block in code_blocks(page)), (
        f"{page.name} needs at least one command marked <!-- run -->"
    )


def _file_is_used(block: Block, blocks: list[Block]) -> bool:
    name = block.argument
    if name.endswith(".json") and '"train"' in block.text:
        return True  # every run config is loaded by test_docs_examples.py
    word = re.compile(rf"(?<![\w.]){re.escape(name)}(?![\w])")
    return any(
        other is not block
        and (
            (other.marker == "run" and word.search(other.text))
            or (other.marker in {"file", "fragment"} and word.search(other.text))
            or (other.marker == "fragment" and other.argument.startswith(f"{name} "))
        )
        for other in blocks
    )


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_every_example_is_run_or_validated(page):
    blocks = code_blocks(page)
    problems = []
    ran = False
    for block in blocks:
        allowed = ALLOWED_MARKERS.get(block.lang)
        if allowed is not None and block.marker not in allowed:
            wanted = " or ".join(f"<!-- {marker}: ... -->" for marker in sorted(allowed))
            problems.append(f"{block.where}: {block.lang} block needs {wanted} above it")
        if block.marker == "run":
            ran = True
        if block.marker == "output" and not ran:
            problems.append(f"{block.where}: output block has no run block before it")
        if block.marker == "not-run" and not block.argument:
            problems.append(f"{block.where}: say why it is not run")
        if block.marker == "file" and not _file_is_used(block, blocks):
            problems.append(f"{block.where}: {block.argument} is never run or validated")
    assert not problems, "\n".join(problems) + "\n(see docs/README.md, 'Writing a page')"


def test_reference_is_up_to_date():
    # In its own process: tests register plugin types that must not reach the reference.
    done = subprocess.run(
        [sys.executable, str(REPO / "docs" / "reference" / "generate.py"), "--check"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr
