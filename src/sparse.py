"""Build and query persistent sparse postings for TF-IDF and SPLADE."""

import sqlite3
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing
from functools import lru_cache
from itertools import batched
from math import log, sqrt
from pathlib import Path
from threading import Lock
from typing import Any

from .models import ProgressReporter, SpladeIndexProgress

_SPLADE_MODEL = "naver/splade-cocondenser-ensembledistil"
_SPLADE_REVISION = "49cf4c7b0db5b870a401ddf5e2669993ef3699c7"
_BUILD_LOCKS = {"tfidf": Lock(), "splade": Lock()}
_SCHEMA = """
CREATE TABLE metadata (signature TEXT);
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY, file_path TEXT, start INTEGER, end INTEGER
);
CREATE TABLE weights (
    term TEXT, chunk_id INTEGER, weight REAL,
    PRIMARY KEY (term, chunk_id)
) WITHOUT ROWID;
"""
_INSERT = "INSERT INTO weights VALUES (?, ?, ?)"
_RANK = """
SELECT file_path, start, end
FROM (
    SELECT chunk_id, sum(weights.weight * query.weight) AS score
    FROM query CROSS JOIN weights USING (term)
    GROUP BY chunk_id
) JOIN chunks ON chunks.id = chunk_id
ORDER BY score DESC, file_path, start, end
"""


def index_signature(path: Path) -> str:
    """Identify the base SQLite file, including after atomic replacement."""
    info = path.stat()
    return f"{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}"


def _cached(path: Path, signature: str) -> sqlite3.Connection | None:
    """Open a ready cache for this particular revision of the base index."""
    if not path.is_file():
        return None
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        if conn.execute("SELECT signature FROM metadata").fetchone() == (
            signature,
        ):
            return conn
    except sqlite3.DatabaseError:
        pass  # Rebuild an unreadable derived index from its source.
    conn.close()
    return None


def open_postings(
    base: Path, source: sqlite3.Connection, signature: str, name: str,
    version: str, populate: Callable[[sqlite3.Connection], None],
    *, cache_directory: Path | None = None,
) -> sqlite3.Connection:
    """Publish complete derived postings atomically and open them."""
    if cache_directory is not None:
        cache_directory.mkdir(parents=True, exist_ok=True)
    path = (cache_directory or base.parent) / f"{name}.sqlite3"
    cache_key = f"{version}:{signature}"
    conn = _cached(path, cache_key)
    if conn is not None:
        return conn
    with _BUILD_LOCKS[name]:
        conn = _cached(path, cache_key)
        if conn is not None:
            return conn
        with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
            pending = Path(temporary) / path.name
            with closing(sqlite3.connect(pending)) as writer, writer:
                writer.executescript(_SCHEMA)
                writer.execute("INSERT INTO metadata VALUES (?)", (cache_key,))
                writer.executemany(
                    "INSERT INTO chunks VALUES (?, ?, ?, ?)",
                    source.execute(
                        "SELECT id, file_path, start, end FROM chunks"
                    ),
                )
                populate(writer)
            if index_signature(base) != signature:
                raise ValueError("Index changed during setup. Try again.")
            pending.replace(path)
        reader = _cached(path, cache_key)
        if reader is None:
            raise ValueError("Derived index changed during setup. Try again.")
    return reader


def rank(
    conn: sqlite3.Connection, query: Iterable[tuple[str, float]],
) -> Iterator[tuple[str, int, int]]:
    """Join query activations to postings and order by sparse dot product."""
    conn.execute(
        "CREATE TEMP TABLE IF NOT EXISTS query "
        "(term TEXT PRIMARY KEY, weight REAL)"
    )
    conn.execute("DELETE FROM query")
    conn.executemany("INSERT INTO query VALUES (?, ?)", query)
    for path, start, end in conn.execute(_RANK):
        yield path, start, end


def _frequencies(
    conn: sqlite3.Connection, stop_words: frozenset[str],
) -> Iterator[tuple[int, Counter[str]]]:
    """Read term counts from the existing chunk, heading and path tokens."""
    for chunk_id, body, heading, path in conn.execute(
        "SELECT rowid, body, heading, path FROM terms"
    ):
        counts = Counter(
            term for field in (body, heading, path) for term in field.split()
            if len(term) > 1 and term not in stop_words
        )
        yield chunk_id, counts


def build_tfidf(
    conn: sqlite3.Connection, target: sqlite3.Connection,
    stop_words: frozenset[str],
) -> None:
    """Store L2-normalized TF-IDF document weights and corpus IDFs."""
    df: Counter[str] = Counter()
    count = 0
    for _, frequencies in _frequencies(conn, stop_words):
        df.update(frequencies.keys())
        count += 1
    idf = {
        term: 1 + log((1 + count) / (1 + freq)) for term, freq in df.items()
    }
    target.execute("CREATE TABLE idf (term TEXT PRIMARY KEY, weight REAL)")
    target.executemany("INSERT INTO idf VALUES (?, ?)", idf.items())
    for chunk_id, frequencies in _frequencies(conn, stop_words):
        weights = {
            term: freq * idf[term] for term, freq in frequencies.items()
        }
        norm = sqrt(sum(weight ** 2 for weight in weights.values()))
        target.executemany(_INSERT, (
            (term, chunk_id, weight / norm) for term, weight in weights.items()
        ))


def tfidf_query(
    conn: sqlite3.Connection, terms: Iterable[str],
) -> Iterator[tuple[str, float]]:
    """Apply fitted IDF to query frequencies for cosine ranking."""
    for term, freq in Counter(terms).items():
        row = conn.execute(
            "SELECT weight FROM idf WHERE term = ?", (term,)
        ).fetchone()
        if row is not None:
            yield term, freq * row[0]


@lru_cache(maxsize=1)
def _splade_model() -> tuple[Any, Any, Any]:
    """Load the pinned pretrained CPU encoder on demand."""
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    tokenizer = AutoTokenizer.from_pretrained(
        _SPLADE_MODEL, revision=_SPLADE_REVISION,
    )
    model = AutoModelForMaskedLM.from_pretrained(
        _SPLADE_MODEL, revision=_SPLADE_REVISION, weights_only=True,
    ).eval()
    return torch, tokenizer, model


def splade_encode(texts: list[str]) -> list[list[tuple[str, float]]]:
    """Max-pool masked log(1 + ReLU(logits)) over positions."""
    torch, tokenizer, model = _splade_model()
    inputs = tokenizer(
        texts, padding=True, truncation=True, max_length=512,
        return_tensors="pt",
    )
    vectors = []
    with torch.inference_mode():
        logits = model(**inputs).logits
        logits.masked_fill_(~inputs.attention_mask.bool().unsqueeze(-1), 0)
        weights = logits.amax(dim=1).relu_().log1p_()
        for row in weights:
            ids = row.nonzero().flatten()
            terms = map(str, ids.tolist())
            vectors.append(list(zip(terms, row[ids].tolist())))
    return vectors


def build_splade(
    conn: sqlite3.Connection, target: sqlite3.Connection,
    read: Callable[[str], str], progress: ProgressReporter,
) -> None:
    """Encode the original text of every indexed source span once."""
    progress("Loading SPLADE model…")
    _splade_model()
    total = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    batch_size = 8
    report_every = max(1, total // (30 * batch_size)) * batch_size
    rows = conn.execute(
        "SELECT id, file_path, start, end FROM chunks ORDER BY id"
    )
    previous, source = None, ""
    done = 0
    progress(SpladeIndexProgress(completed=0, total=total))
    for batch in batched(rows, batch_size):
        texts = []
        for _, path, start, end in batch:
            if previous != path:
                source, previous = read(path), path
            if end > len(source):
                raise ValueError(f"Source changed since indexing: {path}")
            texts.append(source[start:end])
        vectors = splade_encode(texts)
        for (chunk_id, *_), vector in zip(batch, vectors, strict=True):
            target.executemany(_INSERT, (
                (term, chunk_id, weight) for term, weight in vector
            ))
        done += len(batch)
        if done % report_every == 0 or done == total:
            progress(SpladeIndexProgress(completed=done, total=total))


SPLADE_VERSION = f"1:{_SPLADE_MODEL}@{_SPLADE_REVISION}"
