"""Measure recall@5 and query latency on the pinned Vite question set."""

import shlex
import sys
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
from src.models import MinimalSource, RetrievalAlgorithm
from src.repositories import DEFAULT_WORKSPACE, RepositoryStore, Snapshot

_BENCHMARK_WORKSPACE = "data/benchmarks/explorer"
_VITE_URL = "https://github.com/vitejs/vite"
_VITE_REF = "v6.0.0"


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


def measure(
    explorer: Explorer, snapshot: Snapshot, algorithm: RetrievalAlgorithm,
    questions: list[tuple[Question, MinimalSource]],
) -> None:
    """Report first-query cost separately from warmed query latency."""
    label = "TF-IDF" if algorithm == RetrievalAlgorithm.TFIDF else algorithm
    print(f"\n{label.upper()}", flush=True)
    started = perf_counter()
    explorer.query(
        snapshot.id, questions[0][0].question, 5, algorithm,
        lambda message: print(message, file=sys.stderr),
    )
    print(f"First query {(perf_counter() - started) * 1000:.1f} ms")
    scores: dict[str, list[bool]] = defaultdict(list)
    elapsed: list[float] = []
    for row, reference in questions:
        started = perf_counter()
        ranked = explorer.query(
            snapshot.id, row.question, 5, algorithm,
        ).sources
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


def add_workspace_option(parser: ArgumentParser) -> None:
    """Offer the same snapshot lookup options in both benchmarks."""
    parser.add_argument(
        "--workspace",
        help=(
            f"Use a specific workspace. By default, check {DEFAULT_WORKSPACE} "
            f"and then {_BENCHMARK_WORKSPACE}."
        ),
    )


def load_benchmark(
    workspace: str | None,
) -> tuple[Explorer, Snapshot, Benchmark]:
    """Open the exact source snapshot used by the labeled question set."""
    fixture = Path(__file__).with_name("vite-v6.json")
    data = Benchmark.model_validate_json(fixture.read_bytes())
    workspaces = (
        [workspace] if workspace is not None
        else [DEFAULT_WORKSPACE, _BENCHMARK_WORKSPACE]
    )
    for workspace in workspaces:
        store = RepositoryStore(Path(workspace))
        snapshot = next(
            (item for item in store.list()
             if item.name == "vitejs/vite" and item.commit == data.commit),
            None,
        )
        if snapshot is not None:
            print(f"Using Vite {_VITE_REF} from {workspace}", flush=True)
            return Explorer(store), snapshot, data
    raise ValueError(
        f"Vite {_VITE_REF} snapshot not found in {', '.join(workspaces)}. "
        f"Run: uv run python -m src import_repo {_VITE_URL} "
        f"--ref {_VITE_REF} --workspace {shlex.quote(workspaces[0])}"
    )


def read_reference(
    explorer: Explorer, snapshot: Snapshot, row: Question,
) -> tuple[MinimalSource, str]:
    """Read the labeled range in both character offsets and original text."""
    file = explorer.file(snapshot.id, source_file_id(row.path))
    source = SourceText.from_text(file.text)
    if not 1 <= row.start <= row.end <= len(source.breaks):
        raise ValueError(f"Invalid label in {row.path}")
    start = source.breaks[row.start - 1]
    end = (source.breaks[row.end] if row.end < len(source.breaks)
           else len(source.text))
    return MinimalSource(
        file_path=row.path, first_character_index=start,
        last_character_index=end,
    ), source.text[start:end]


def main() -> None:
    """Read a ready Vite snapshot and print recall and timing summaries."""
    parser = ArgumentParser(description=__doc__)
    add_workspace_option(parser)
    parser.add_argument(
        "--algorithm", choices=("all", *RetrievalAlgorithm), default="all",
    )
    options = parser.parse_args()
    questions = []
    try:
        explorer, snapshot, data = load_benchmark(options.workspace)
        for row in data.questions:
            reference, _ = read_reference(explorer, snapshot, row)
            questions.append((row, reference))
    except ValueError as error:
        parser.error(str(error))
    algorithms = (
        list(RetrievalAlgorithm) if options.algorithm == "all"
        else [RetrievalAlgorithm(options.algorithm)]
    )
    for algorithm in algorithms:
        measure(explorer, snapshot, algorithm, questions)


if __name__ == "__main__":
    main()
