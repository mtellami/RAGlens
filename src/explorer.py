"""Search and navigate repositories using immutable snapshot sources."""

import hashlib
import re
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from pydantic import BaseModel

from .generation import AnswerGenerator
from .index import open_index, open_retriever, read_source, source_file_id
from .models import MinimalSource, ProgressReporter, RetrievalAlgorithm
from .repositories import RepositoryStore, Snapshot


class SourceLocation(MinimalSource):
    """A source range with stable IDs and one-based display lines."""

    id: str
    file_id: str
    start_line: int
    end_line: int
    excerpt: str
    url: str | None


class SearchResults(BaseModel):
    """Ranked evidence for a question about one snapshot."""

    snapshot_id: str
    question: str
    sources: list[SourceLocation]


class RepositoryAnswer(BaseModel):
    """An answer with the exact numbered evidence used in the prompt."""

    text: str
    evidence: dict[int, str]
    prompt_tokens: int = 0


class AnswerResults(SearchResults):
    """A snapshot answer and its ranked evidence."""

    answer: RepositoryAnswer


class SymbolLocation(SourceLocation):
    """A definition or candidate reference with its parsed identifier."""

    name: str
    kind: str


class SourceFile(BaseModel):
    """The original decoded text of an indexed file."""

    file_path: str
    text: str


@dataclass(frozen=True)
class SourceText:
    """Decoded text and indexed starting offsets for its display lines."""

    text: str
    breaks: list[int]

    @classmethod
    def from_text(cls, text: str) -> "SourceText":
        """Build a line index while retaining original line endings."""
        endings = re.finditer(r"\r\n|\r|\n", text)
        return cls(text, [0, *(match.end() for match in endings)])


class Explorer:
    """Use the same snapshot lookup for both CLI and HTTP callers."""

    def __init__(
        self, store: RepositoryStore, *, cache_directory: Path | None = None,
    ) -> None:
        """Set the workspace used for source and index reads."""
        self.store = store
        self.cache_directory = cache_directory

    def _read(self, directory: Path, path: str) -> str:
        """Read only a source file within the snapshot."""
        corpus = directory / "source"
        target = (corpus / path).resolve()
        if not target.is_relative_to(corpus):
            raise KeyError("Source file not found")
        return read_source(target)

    def file(self, snapshot_id: str, file_id: str) -> SourceFile:
        """Load a file using its indexed opaque ID."""
        directory = self.store.directory(snapshot_id)
        with open_index(directory) as conn:
            row = conn.execute(
                "SELECT path FROM files WHERE id = ?", (file_id,)
            ).fetchone()
        if row is None:
            raise KeyError("Source file not found")
        return SourceFile(file_path=row[0], text=self._read(directory, row[0]))

    @staticmethod
    def _location(
        snapshot: Snapshot, file_id: str, path: str,
        start: int, end: int, source: SourceText,
    ) -> SourceLocation:
        """Build stable source metadata and a commit-pinned permalink."""
        first = bisect_right(source.breaks, start)
        last = bisect_right(source.breaks, end - 1)
        identity = f"{snapshot.id}:{file_id}:{start}:{end}"
        url = None
        if snapshot.commit:
            url = (
                f"{snapshot.source}/blob/{snapshot.commit}/{quote(path)}"
                f"#L{first}-L{last}"
            )
        return SourceLocation(
            id=hashlib.sha256(identity.encode()).hexdigest(),
            file_id=file_id, file_path=path, start_line=first, end_line=last,
            excerpt=source.text[start:end], url=url,
            first_character_index=start,
            last_character_index=end,
        )

    def query(
        self, snapshot_id: str, question: str, k: int,
        algorithm: RetrievalAlgorithm = RetrievalAlgorithm.BM25,
        progress: ProgressReporter | None = None,
    ) -> SearchResults:
        """Rank the selected snapshot's excerpts with the chosen algorithm."""
        snapshot = self.store.get(snapshot_id)
        directory = self.store.directory(snapshot_id)
        sources: list[SourceLocation] = []
        texts: dict[str, SourceText] = {}
        with open_retriever(
            directory, algorithm,
            source=lambda path: self._read(directory, path),
            progress=progress,
            cache_directory=(self.cache_directory / snapshot_id
                             if self.cache_directory is not None else None),
        ) as retrieve:
            for hit in retrieve(question, k):
                path = hit.file_path
                file_id = source_file_id(path)
                if path not in texts:
                    texts[path] = SourceText.from_text(
                        self._read(directory, path)
                    )
                sources.append(self._location(
                    snapshot, file_id, path, hit.first_character_index,
                    hit.last_character_index, texts[path],
                ))
        return SearchResults(
            snapshot_id=snapshot_id, question=question, sources=sources,
        )

    @staticmethod
    def answer(
        results: SearchResults, generator: AnswerGenerator,
    ) -> RepositoryAnswer:
        """Generate an answer and map utilized prompt numbers to source IDs."""
        reply = generator.generate(results.question, [
            f"{hit.file_path}:{hit.start_line}-{hit.end_line}\n{hit.excerpt}"
            for hit in results.sources
        ])
        return RepositoryAnswer(
            text=reply.text,
            evidence={
                index + 1: results.sources[index].id
                for index in reply.evidence
            },
            prompt_tokens=reply.prompt_tokens,
        )

    def symbols(
        self, snapshot_id: str, name: str, references: bool,
    ) -> list[SymbolLocation]:
        """Search definitions by prefix or candidate references by name."""
        snapshot = self.store.get(snapshot_id)
        directory = self.store.directory(snapshot_id)
        if not name.strip():
            return []
        if references:
            predicate, parameter = "kind = 'reference' AND name = ?", name
        else:
            predicate = "kind <> 'reference' AND name LIKE ? ESCAPE '\\'"
            parameter = (
                name.replace("\\", "\\\\").replace("%", "\\%")
                .replace("_", "\\_") + "%"
            )
        with open_index(directory) as conn:
            rows = conn.execute(
                "SELECT name, kind, file_id, path, start, end "
                "FROM symbols JOIN files ON symbols.file_id = files.id "
                f"WHERE {predicate} "
                "ORDER BY name <> ? COLLATE BINARY, name, path, start "
                "LIMIT 100",
                (parameter, name),
            ).fetchall()
        texts: dict[str, SourceText] = {}
        matches = []
        for name, kind, file_id, path, start, end in rows:
            if path not in texts:
                texts[path] = SourceText.from_text(self._read(directory, path))
            location = self._location(
                snapshot, file_id, path, start, end, texts[path],
            )
            matches.append(SymbolLocation(
                **location.model_dump(), name=name, kind=kind,
            ))
        return matches
