"""Read the guide pages and their ``<!-- ... -->`` test markers.

The markers are described in ``docs/README.md`` under "Writing a page".
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GUIDE = REPO / "docs" / "guide"

_MARKER = re.compile(r"^\s*<!--\s*(file|fragment|run|output|not-run)\b:?\s*(.*?)\s*-->\s*$")
_FENCE = re.compile(r"^(\s*)```([\w-]*)\s*$")


def guide_pages() -> list[Path]:
    return sorted(GUIDE.glob("*.md"))


@dataclass(frozen=True)
class Block:
    page: Path
    line: int
    lang: str
    text: str
    marker: str | None
    argument: str

    @property
    def where(self) -> str:
        return f"{self.page.relative_to(REPO)}:{self.line}"


def code_blocks(page: Path) -> list[Block]:
    """Fenced blocks of ``page``, each with the marker on the line just above it."""

    lines = page.read_text(encoding="utf-8").splitlines()
    blocks: list[Block] = []
    index = 0
    while index < len(lines):
        opening = _FENCE.match(lines[index])
        if opening is None:
            index += 1
            continue
        indent, lang = opening.groups()
        marker = _MARKER.match(lines[index - 1]) if index else None
        start = index
        body: list[str] = []
        index += 1
        while index < len(lines) and lines[index].strip() != "```":
            body.append(lines[index].removeprefix(indent))
            index += 1
        if index == len(lines):
            raise AssertionError(f"{page}:{start + 1}: code block is never closed")
        blocks.append(
            Block(
                page=page,
                line=start + 1,
                lang=lang,
                text="\n".join(body) + "\n",
                marker=marker.group(1) if marker else None,
                argument=marker.group(2) if marker else "",
            )
        )
        index += 1
    return blocks


def fragment_target(block: Block) -> tuple[str, list[str]]:
    """``<!-- fragment: base.json at a.b.c -->`` -> ``("base.json", ["a", "b", "c"])``."""

    match = re.fullmatch(r"(\S+) at (\S+)", block.argument)
    if match is None:
        raise AssertionError(f"{block.where}: write the marker as 'fragment: FILE at a.b.c'")
    return match.group(1), match.group(2).split(".")


def json_values(block: Block) -> list[object]:
    """Every JSON value in the block; a fragment may list several alternatives."""

    decoder = json.JSONDecoder()
    values = []
    text = block.text.strip()
    while text:
        try:
            value, end = decoder.raw_decode(text)
        except json.JSONDecodeError as exc:
            raise AssertionError(f"{block.where}: not valid JSON: {exc}") from exc
        values.append(value)
        text = text[end:].strip()
    return values


def missing_output_line(expected: str, actual: str) -> str | None:
    """First line of ``expected`` not found, in order, in ``actual``.

    ``...`` matches any text within a line.
    """

    remaining = iter(actual.splitlines())
    for line in expected.splitlines():
        if not line.strip():
            continue
        pattern = ".*".join(re.escape(part) for part in line.rstrip().split("..."))
        if not any(re.search(pattern, candidate) for candidate in remaining):
            return line
    return None
