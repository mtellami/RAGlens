"""Find searchable chunks without modifying the original source text."""

import ast
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    """An interval and its structural context."""

    start: int
    end: int
    heading: str


def _windows(
    text: str, start: int, end: int, heading: str, limit: int
) -> Iterator[Chunk]:
    """Split a region on nearby line endings, with bounded overlap."""
    while start < end:
        stop = min(start + limit, end)
        if stop < end:
            newline = text.rfind("\n", start + limit // 2, stop)
            if newline > start:
                stop = newline + 1

        left = start
        right = stop
        while left < right and text[left].isspace():
            left += 1
        while right > left and text[right - 1].isspace():
            right -= 1
        if left < right:
            yield Chunk(left, right, heading)

        if stop == end:
            break
        lookback = min(limit // 8, 200)
        overlap_line = text.rfind("\n", stop - lookback - 1, stop - 1)
        start = overlap_line + 1 if overlap_line >= start else stop - lookback


def _python_regions(
    text: str, limit: int
) -> list[tuple[int, int, str]]:
    """Use complete symbols and split large classes by method."""
    tree = ast.parse(text)
    line_breaks = re.finditer(r"\r\n?|\n", text)
    boundaries = [0, *(match.end() for match in line_breaks)]
    if boundaries[-1] != len(text):
        boundaries.append(len(text))
    regions: list[tuple[int, int, str]] = []

    def visit(
        nodes: list[ast.stmt], start: int, end: int, parent: str
    ) -> None:
        """Partition a scope around its immediate definitions."""
        cursor = start
        for node in nodes:
            if not isinstance(
                node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                continue
            first_line = min(
                [node.lineno] + [item.lineno for item in node.decorator_list]
            )
            first = boundaries[first_line - 1]
            last = boundaries[node.end_lineno or node.lineno]
            if first < cursor:
                continue
            if cursor < first:
                regions.append((cursor, first, parent))
            heading = f"{parent} {node.name}".strip()
            if isinstance(node, ast.ClassDef) and last - first > limit:
                visit(node.body, first, last, heading)
            else:
                regions.append((first, last, heading))
            cursor = last
        if cursor < end:
            regions.append((cursor, end, parent))

    visit(tree.body, 0, len(text), "")
    return regions


_MARKDOWN_BOUNDARY = re.compile(
    r"(?m)^(?P<heading>#{1,6}[ \t]+[^\r\n]+)|(?:\r?\n[ \t]*){2,}"
)


def _text_regions(text: str, limit: int) -> Iterator[tuple[int, int, str]]:
    """Pack adjacent paragraphs within sections and retain heading context."""
    start = 0
    previous = 0
    heading = ""
    headings: list[tuple[int, str]] = []
    for match in _MARKDOWN_BOUNDARY.finditer(text):
        title = match.group("heading")
        boundary = match.start() if title else match.end()
        if title:
            if start < boundary:
                yield start, boundary, heading
            level = len(title) - len(title.lstrip("#"))
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, title[level:].strip()))
            heading = " ".join(value for _, value in headings)
            start = boundary
        elif boundary - start > limit:
            cut = previous if previous > start else boundary
            yield start, cut, heading
            start = cut
        previous = boundary
    if len(text) - start > limit and start < previous < len(text):
        yield start, previous, heading
        start = previous
    if start < len(text):
        yield start, len(text), heading


def split_chunks(text: str, suffix: str, limit: int) -> Iterator[Chunk]:
    """Yield bounded Python or prose chunks with exact source offsets."""
    regions: Iterable[tuple[int, int, str]]
    if suffix == ".py":
        try:
            regions = _python_regions(text, limit)
        except (SyntaxError, ValueError, RecursionError):
            regions = [(0, len(text), "")]
    else:
        regions = _text_regions(text, limit)
    for start, end, heading in regions:
        yield from _windows(text, start, end, heading, limit)
