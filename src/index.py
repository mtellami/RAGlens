"""Build and query a local SQLite FTS5 index."""

import hashlib
import os
import re
import sqlite3
import tempfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

from tqdm import tqdm

from .chunks import split_chunks
from . import sparse
from .models import MinimalSource, ProgressReporter, RetrievalAlgorithm
from .symbols import SCRIPT_SUFFIXES, SYMBOL_SCHEMA, source_symbols

INDEX_NAME = "index.sqlite3"
_SUFFIXES = {".py", ".md", ".txt"}
_WORD = re.compile(r"[^\W_]+(?:_[^\W_]+)*")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_STOP_WORDS = frozenset("""
a about all an and any are as at be been by can could did do does for from
get give had has have how i if in into is it its me of on or our should
so some than that the their them then there these they this those to up
use used using was we were what when where which who why will with would
you your
""".split())
_SCHEMA = """
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY,
    file_path TEXT NOT NULL,
    start INTEGER NOT NULL,
    end INTEGER NOT NULL
);
CREATE VIRTUAL TABLE terms USING fts5(
    body, heading, path, tokenize='porter unicode61'
);
"""


def _tokens(text: str) -> Iterator[str]:
    """Retain compound identifiers and also emit their searchable parts."""
    for word in _WORD.findall(text):
        parts = _CAMEL.sub("_", word).lower().split("_")
        if len(parts) > 1:
            compound = "".join(parts)
            if compound:
                yield compound
        yield from (part for part in parts if part)


def read_source(path: Path) -> str:
    """Decode a source file while preserving its original line endings."""
    return path.read_bytes().decode("utf-8")


def source_file_id(path: str) -> str:
    """Provide an opaque stable ID for a repository-relative path."""
    return hashlib.sha256(path.encode()).hexdigest()


def _files(root: Path, suffixes: set[str]) -> list[Path]:
    """Select regular supported files in a stable order."""
    if not root.is_dir():
        raise ValueError(f"corpus directory does not exist: {root}")
    files = sorted(
        path for path in root.rglob("*")
        if path.suffix.lower() in suffixes
        and path.is_file() and not path.is_symlink()
    )
    if not files:
        raise ValueError(f"no Python, Markdown or text files found in {root}")
    return files


def build_index(
    raw: Path, processed: Path, limit: int, *, managed: bool = False,
) -> int:
    """Build a replacement database and atomically publish it."""
    files = _files(raw, _SUFFIXES | SCRIPT_SUFFIXES if managed else _SUFFIXES)
    processed.mkdir(parents=True, exist_ok=True)
    count = 0
    with tempfile.TemporaryDirectory(dir=processed) as temporary:
        database = Path(temporary) / INDEX_NAME
        with closing(sqlite3.connect(database)) as conn, conn:
            conn.executescript(_SCHEMA)
            if managed:
                conn.executescript(SYMBOL_SCHEMA)
            for path in tqdm(files, desc="Indexing", unit="file"):
                try:
                    text = read_source(path)
                except UnicodeDecodeError:
                    tqdm.write(f"Skipped non-UTF-8 source: {path}")
                    continue
                relative = (
                    path.relative_to(raw).as_posix() if managed
                    else Path(os.path.relpath(path)).as_posix()
                )
                suffix = path.suffix.lower()
                if managed:
                    file_id = source_file_id(relative)
                    conn.execute(
                        "INSERT INTO files VALUES (?, ?)", (file_id, relative)
                    )
                    conn.executemany(
                        "INSERT INTO symbols VALUES (?, ?, ?, ?, ?)",
                        ((symbol.name, file_id, symbol.start, symbol.end,
                          symbol.kind)
                         for symbol in source_symbols(text, suffix)),
                    )
                path_tokens = " ".join(_tokens(relative))
                rows = []
                for chunk in split_chunks(text, suffix, limit):
                    count += 1
                    rows.append((
                        count, relative, chunk.start, chunk.end,
                        " ".join(_tokens(text[chunk.start:chunk.end])),
                        " ".join(_tokens(chunk.heading)), path_tokens,
                    ))
                conn.executemany(
                    "INSERT INTO chunks VALUES (?, ?, ?, ?)",
                    (row[:4] for row in rows),
                )
                conn.executemany(
                    "INSERT INTO terms(rowid, body, heading, path) "
                    "VALUES (?, ?, ?, ?)",
                    ((row[0], *row[4:]) for row in rows),
                )
            if not count:
                raise ValueError("the corpus did not produce any chunks")
            conn.execute("INSERT INTO terms(terms) VALUES ('optimize')")
        database.replace(processed / INDEX_NAME)
    return count


@contextmanager
def open_index(processed: Path) -> Iterator[sqlite3.Connection]:
    """Open an existing index read-only."""
    path = processed / INDEX_NAME
    if not path.is_file():
        raise ValueError(f"index not found at {path}; run index first")
    with closing(sqlite3.connect(
        f"{path.resolve().as_uri()}?mode=ro", uri=True
    )) as conn:
        yield conn


def _overlap(left: MinimalSource, right: MinimalSource) -> int:
    """Measure shared characters in two intervals from one file."""
    return max(
        0, min(left.last_character_index, right.last_character_index)
        - max(left.first_character_index, right.first_character_index)
    )


def _redundant(hit: MinimalSource, kept: list[MinimalSource]) -> bool:
    """Avoid filling the result list with nearly identical same-file spans."""
    return any(
        hit.file_path == other.file_path
        and _overlap(hit, other) > 0.65 * min(
            hit.last_character_index - hit.first_character_index,
            other.last_character_index - other.first_character_index,
        )
        for other in kept
    )


def _distinct(
    rows: Iterable[tuple[str, int, int]], k: int,
) -> list[MinimalSource]:
    """Apply the same span deduplication to every algorithm's ranking."""
    kept: list[MinimalSource] = []
    for path, start, end in rows:
        hit = MinimalSource(
            file_path=path,
            first_character_index=start,
            last_character_index=end,
        )
        if not _redundant(hit, kept):
            kept.append(hit)
            if len(kept) == k:
                break
    return kept


def _query_tokens(question: str) -> Iterator[str]:
    """Use the same compound splitting and stop words for lexical queries."""
    return (
        token for token in _tokens(question)
        if len(token) > 1 and token not in _STOP_WORDS
    )


def search(
    conn: sqlite3.Connection, question: str, k: int,
) -> list[MinimalSource]:
    """Return up to k distinct source spans in BM25 order."""
    tokens = list(dict.fromkeys(_query_tokens(question)))[:48]
    if k == 0 or not tokens:
        return []
    expression = " OR ".join(f'"{term}"' for term in tokens)
    rows = conn.execute(
        "SELECT file_path, start, end FROM terms "
        "JOIN chunks ON terms.rowid = chunks.id "
        "WHERE terms MATCH ? "
        "ORDER BY bm25(terms, 1.0, 2.5, 1.4), file_path, start, end",
        (expression,),
    )
    return _distinct(rows, k)


@contextmanager
def open_retriever(
    processed: Path, algorithm: RetrievalAlgorithm = RetrievalAlgorithm.BM25,
    *, source: Callable[[str], str] | None = None,
    progress: ProgressReporter | None = None,
    cache_directory: Path | None = None,
) -> Iterator[Callable[[str, int], list[MinimalSource]]]:
    """Select a ranker, lazily opening its index for the first real query."""
    if algorithm == RetrievalAlgorithm.BM25:
        with open_index(processed) as conn:
            yield lambda question, k: search(conn, question, k)
        return

    base = processed / INDEX_NAME
    with ExitStack() as stack:
        signature = sparse.index_signature(base) if base.is_file() else ""
        conn = stack.enter_context(open_index(processed))
        if sparse.index_signature(base) != signature:
            raise ValueError("Index changed while opening it. Try again.")
        postings: sqlite3.Connection | None = None
        report = progress or (lambda _: None)

        def retrieve(question: str, k: int) -> list[MinimalSource]:
            nonlocal postings
            if k == 0 or not question.strip():
                return []
            vector: Iterable[tuple[str, float]]
            if algorithm == RetrievalAlgorithm.TFIDF:
                if postings is None:
                    derived = sparse.open_postings(
                        base, conn, signature, "tfidf", "1",
                        lambda db: sparse.build_tfidf(conn, db, _STOP_WORDS),
                        cache_directory=cache_directory,
                    )
                    postings = stack.enter_context(closing(derived))
                vector = sparse.tfidf_query(postings, _query_tokens(question))
            else:
                if postings is None:
                    read = source or (lambda path: read_source(Path(path)))
                    derived = sparse.open_postings(
                        base, conn, signature, "splade", sparse.SPLADE_VERSION,
                        lambda db: sparse.build_splade(conn, db, read, report),
                        cache_directory=cache_directory,
                    )
                    postings = stack.enter_context(closing(derived))
                report("Ranking excerpts with SPLADE…")
                vector = sparse.splade_encode([question])[0]
            return _distinct(sparse.rank(postings, vector), k)

        yield retrieve
