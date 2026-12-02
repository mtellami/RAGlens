"""Extract named definitions and candidate references from source files."""

import ast
import io
import re
import tokenize
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from keyword import iskeyword

import tree_sitter_javascript
import tree_sitter_typescript
from tree_sitter import Language, Node, Parser

SCRIPT_SUFFIXES = frozenset({".js", ".jsx", ".ts", ".tsx"})
CODE_SUFFIXES = SCRIPT_SUFFIXES | {".py"}

SYMBOL_SCHEMA = """
CREATE TABLE files (
    id TEXT PRIMARY KEY,
    path TEXT UNIQUE NOT NULL
);
CREATE TABLE symbols (
    name TEXT NOT NULL,
    file_id TEXT NOT NULL REFERENCES files(id),
    start INTEGER NOT NULL,
    end INTEGER NOT NULL,
    kind TEXT NOT NULL
);
CREATE INDEX symbol_name ON symbols(name);
"""

_DEFINITIONS = {
    "function_declaration": "function",
    "function_signature": "function",
    "generator_function_declaration": "function",
    "class_declaration": "class",
    "abstract_class_declaration": "class",
    "method_definition": "method",
    "method_signature": "method",
    "abstract_method_signature": "method",
    "interface_declaration": "interface",
    "type_alias_declaration": "type",
    "enum_declaration": "enum",
    "variable_declarator": "variable",
    "public_field_definition": "field",
}
_IDENTIFIERS = {
    "identifier", "property_identifier", "private_property_identifier",
    "type_identifier", "shorthand_property_identifier",
    "shorthand_property_identifier_pattern",
}


@dataclass(frozen=True)
class Symbol:
    """A character span for one definition or candidate reference."""

    name: str
    start: int
    end: int
    kind: str


def python_symbols(text: str) -> Iterator[Symbol]:
    """Classify Python tokens from the AST and retain exact token spans."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return

    # AST columns are UTF-8 byte counts. Tokenizer columns count characters.
    anchors: dict[tuple[int, int], str] = {}
    definitions = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    for node in ast.walk(tree):
        if isinstance(node, definitions):
            anchors[node.lineno, node.col_offset] = (
                "class" if isinstance(node, ast.ClassDef) else "function"
            )
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            anchors[node.lineno, node.col_offset] = "variable"

    lines = re.split(r"\r\n|\r|\n", text)
    starts = [0, *(match.end() for match in re.finditer(r"\r\n|\r|\n", text))]
    # Normalize line endings only for tokenization. The saved spans use starts.
    tokens = tokenize.generate_tokens(io.StringIO("\n".join(lines)).readline)
    declaration = ""
    try:
        for token in tokens:
            if token.type != tokenize.NAME:
                continue
            line, column = token.start
            byte_column = len(lines[line - 1][:column].encode())
            kind = anchors.get((line, byte_column), "reference")
            if token.string == "async" and kind == "function":
                declaration = kind
                continue
            if token.string in {"def", "class"}:
                declaration = kind if kind != "reference" else declaration
                continue
            if token.string.isidentifier() and not iskeyword(token.string):
                start = starts[line - 1] + column
                yield Symbol(
                    token.string, start, start + len(token.string),
                    declaration or kind,
                )
                declaration = ""
    except (IndentationError, tokenize.TokenError):
        return


@lru_cache(maxsize=3)
def _language(suffix: str) -> Language:
    """Select a grammar shared safely between parser instances."""
    if suffix == ".tsx":
        return Language(tree_sitter_typescript.language_tsx())
    if suffix == ".ts":
        return Language(tree_sitter_typescript.language_typescript())
    return Language(tree_sitter_javascript.language())


def _byte_offsets(text: str) -> dict[int, int]:
    """Record where Unicode changes byte offsets into character offsets."""
    offsets = {0: 0}
    byte = 0
    for char, value in enumerate(text, 1):
        width = len(value.encode())
        if width != 1:
            offsets[byte] = char - 1
            offsets[byte + width] = char
        byte += width
    return offsets


def script_symbols(text: str, suffix: str) -> Iterator[Symbol]:
    """Extract JavaScript and TypeScript symbols from identifier nodes."""
    raw = text.encode()
    root = Parser(_language(".js" if suffix == ".jsx" else suffix)).parse(
        raw
    ).root_node
    offsets = _byte_offsets(text) if not text.isascii() else {0: 0}
    boundaries = sorted(offsets)

    def character(byte: int) -> int:
        """Translate a Tree-sitter token boundary to a character offset."""
        anchor = boundaries[bisect_right(boundaries, byte) - 1]
        return offsets[anchor] + byte - anchor

    nodes: list[Node] = [root]
    while nodes:
        node = nodes.pop()
        if node.type in _IDENTIFIERS and not node.is_missing:
            parent = node.parent
            kind = "reference"
            if parent is not None:
                if parent.child_by_field_name("name") == node:
                    kind = _DEFINITIONS.get(parent.type, kind)
            start, end = node.start_byte, node.end_byte
            if start < end:
                yield Symbol(
                    raw[start:end].decode(), character(start),
                    character(end), kind,
                )
        elif node.type != "comment":
            nodes.extend(reversed(node.named_children))


def source_symbols(text: str, suffix: str) -> Iterator[Symbol]:
    """Yield the symbols supported by the corresponding parser."""
    if suffix == ".py":
        yield from python_symbols(text)
    elif suffix in SCRIPT_SUFFIXES:
        yield from script_symbols(text, suffix)
