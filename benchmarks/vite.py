"""Measure recall@5 and query latency on the pinned Vite question set."""

from argparse import ArgumentParser
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

from pydantic import BaseModel

from src.evaluation import matches
from src.explorer import Explorer, SourceText
from src.index import source_file_id
from src.models import MinimalSource
from src.repositories import DEFAULT_WORKSPACE, RepositoryStore


class Question(BaseModel):
    """Question and manually labeled inclusive one-based source lines."""

    group: str
    path: str
    start: int
    end: int
    question: str


class Benchmark(BaseModel):
    """Questions labeled against one exact commit."""

    commit: str
    questions: list[Question]


def main() -> None:
    """Read a ready Vite snapshot and print recall and timing summaries."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", default=DEFAULT_WORKSPACE)
    options = parser.parse_args()
    fixture = Path(__file__).with_name("vite-v6.json")
    data = Benchmark.model_validate_json(fixture.read_bytes())
    store = RepositoryStore(Path(options.workspace))
    snapshot = next(
        (item for item in store.list()
         if item.name == "vitejs/vite" and item.commit == data.commit),
        None,
    )
    if snapshot is None:
        parser.error("Import https://github.com/vitejs/vite --ref v6.0.0")
    explorer = Explorer(store)
    scores: dict[str, list[bool]] = defaultdict(list)
    elapsed: list[float] = []
    for row in data.questions:
        file = explorer.file(snapshot.id, source_file_id(row.path))
        source = SourceText.from_text(file.text)
        if not 1 <= row.start <= row.end <= len(source.breaks):
            parser.error(f"Invalid label in {row.path}")
        end = (source.breaks[row.end] if row.end < len(source.breaks)
               else len(source.text))
        reference = MinimalSource(
            file_path=row.path, first_character_index=source.breaks[
                row.start - 1
            ], last_character_index=end,
        )
        started = perf_counter()
        ranked = explorer.query(snapshot.id, row.question, 5).sources
        elapsed.append((perf_counter() - started) * 1000)
        found = any(matches(reference, hit) for hit in ranked)
        scores[row.group].append(found)
        print(f"{'hit ' if found else 'miss'} [{row.group}] {row.question}")

    for group, values in scores.items():
        print(f"{group} recall@5 {sum(values) / len(values):.0%}")
    good = sum(sum(values) for values in scores.values())
    overall = good / len(elapsed)
    print(f"Overall recall@5 {overall:.0%} ({good}/{len(elapsed)})")
    p95 = sorted(elapsed)[ceil(0.95 * len(elapsed)) - 1]
    print(f"Latency median {median(elapsed):.1f} ms, p95 {p95:.1f} ms")


if __name__ == "__main__":
    main()
