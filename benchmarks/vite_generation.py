"""Compare local answer models on the same ranked Vite evidence."""

from argparse import ArgumentParser
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

from pydantic import BaseModel
from tqdm import tqdm

from src.explorer import Explorer, RepositoryAnswer, SearchResults
from src.generation import ANSWER_MODELS, Generator
from src.models import RetrievalAlgorithm
from src.repositories import Snapshot

from .vite import Benchmark, Question, add_workspace_option, load_benchmark
from .vite import read_reference

_TOP_K = 5
_OUTPUT = Path("data/output/benchmarks/vite-generation.json")


class ViteEvidence(BaseModel):
    """Reference lines and ranked candidates shared by all models."""

    reference: Question
    reference_excerpt: str
    search: SearchResults


class TimedAnswer(BaseModel):
    """An answer, its actual prompt evidence, and its elapsed time."""

    question: str
    answer: RepositoryAnswer
    elapsed_ms: float


class ModelRun(BaseModel):
    """First-answer timing and warm timings for one checkpoint."""

    model: str
    first_answer_ms: float
    warm_median_ms: float | None
    warm_p95_ms: float | None
    answers: list[TimedAnswer]


class GenerationReport(BaseModel):
    """Measurements and supporting text for a like-for-like review."""

    commit: str
    algorithm: RetrievalAlgorithm = RetrievalAlgorithm.BM25
    k: int = _TOP_K
    questions: list[ViteEvidence]
    runs: list[ModelRun]


def measure(
    explorer: Explorer, snapshot: Snapshot, fixture: Benchmark,
    models: tuple[str, ...],
) -> GenerationReport:
    """Retrieve once per question, then measure one model at a time."""
    questions = []
    for row in fixture.questions:
        _, excerpt = read_reference(explorer, snapshot, row)
        search = explorer.query(
            snapshot.id, row.question, _TOP_K, RetrievalAlgorithm.BM25,
        )
        questions.append(ViteEvidence(
            reference=row, reference_excerpt=excerpt, search=search,
        ))
    first = next((row.search for row in questions if row.search.sources), None)
    if first is None:
        raise ValueError("No Vite question retrieved evidence for generation")

    runs = []
    for model in models:
        try:
            run = measure_model(explorer, model, first, questions)
        except (OSError, RuntimeError, ValueError) as error:
            raise ValueError(f"{model}: {error}") from error
        runs.append(run)
        warm = "No prompts generated"
        if run.warm_median_ms is not None and run.warm_p95_ms is not None:
            warm = (
                f"warm median {run.warm_median_ms:.1f} ms, "
                f"p95 {run.warm_p95_ms:.1f} ms"
            )
        print(f"{model}  First answer {run.first_answer_ms:.1f} ms  {warm}",
              flush=True)
    return GenerationReport(
        commit=fixture.commit, questions=questions, runs=runs,
    )


def measure_model(
    explorer: Explorer, model: str, first: SearchResults,
    questions: list[ViteEvidence],
) -> ModelRun:
    """Measure lazy setup once, then time the same set of warm answers."""
    generator = Generator(model)
    start = perf_counter()
    explorer.answer(first, generator)
    first_ms = (perf_counter() - start) * 1000

    answers = []
    for row in tqdm(questions, desc=model, unit="question"):
        start = perf_counter()
        answer = explorer.answer(row.search, generator)
        answers.append(TimedAnswer(
            question=row.search.question, answer=answer,
            elapsed_ms=(perf_counter() - start) * 1000,
        ))
    warm = sorted(
        row.elapsed_ms for row in answers if row.answer.prompt_tokens
    )
    return ModelRun(
        model=model, first_answer_ms=first_ms,
        warm_median_ms=median(warm) if warm else None,
        warm_p95_ms=warm[ceil(0.95 * len(warm)) - 1] if warm else None,
        answers=answers,
    )


def main() -> None:
    """Run all built-in models, or one model selected with --model."""
    parser = ArgumentParser(description=__doc__)
    add_workspace_option(parser)
    parser.add_argument("--model", choices=ANSWER_MODELS)
    parser.add_argument("--output", type=Path, default=_OUTPUT)
    options = parser.parse_args()
    models = (options.model,) if options.model else ANSWER_MODELS
    try:
        explorer, snapshot, fixture = load_benchmark(options.workspace)
        report = measure(explorer, snapshot, fixture, models)
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(
            report.model_dump_json(indent=2) + "\n", encoding="utf-8",
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved {options.output}")


if __name__ == "__main__":
    main()
