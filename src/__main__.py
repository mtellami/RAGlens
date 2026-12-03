"""Command-line interface for indexing, search, generation and evaluation."""

import sqlite3
import sys
from collections.abc import Callable
from itertools import batched
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypeVar

import fire
from pydantic import BaseModel, ValidationError
from tqdm import tqdm

from .evaluation import ReferenceDataset, recall
from .explorer import AnswerResults, Explorer
from .generation import DEFAULT_MODEL, Generator
from .index import build_index, open_retriever
from .models import (
    MAX_CHUNK_SIZE,
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    ProgressUpdate,
    RagDataset,
    RetrievalAlgorithm,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    UnansweredQuestion,
)
from .repositories import DEFAULT_WORKSPACE, RepositoryStore

_RAW = "data/raw"
_PROCESSED = "data/processed"
_OUTPUT = "data/output"
_Model = TypeVar("_Model", bound=BaseModel)


def _read_json(path: Path, model: type[_Model]) -> _Model:
    """Read a Pydantic payload and include the path in validation errors."""
    try:
        return model.model_validate_json(path.read_bytes())
    except ValidationError as error:
        issue = error.errors(
            include_url=False, include_context=False, include_input=False
        )[0]
        location = ".".join(map(str, issue["loc"])) or "document"
        raise ValueError(f"{path}: {location}: {issue['msg']}") from error


def _write_json(path: Path, payload: BaseModel) -> None:
    """Write complete JSON to the destination, then print its saved path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(payload.model_dump_json(indent=2) + "\n")
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Saved {path}")


def _batch_output(input_path: Path, save_directory: str) -> Path:
    """Keep a batch command from overwriting its input file."""
    output = Path(save_directory) / input_path.name
    if output.resolve() == input_path.resolve():
        raise ValueError("save_directory must be separate from the input")
    return output


def _validate_k(k: int) -> None:
    """Validate the requested result count."""
    if type(k) is not int or k < 0:
        raise ValueError("k must be a non-negative integer")


def _lookup(
    retrieve: Callable[[str, int], list[MinimalSource]],
    question: UnansweredQuestion, k: int,
) -> MinimalSearchResults:
    """Convert an indexed lookup into the public result model."""
    return MinimalSearchResults(
        question_id=question.question_id,
        question=question.question,
        retrieved_sources=retrieve(question.question, k),
    )


def _progress(message: ProgressUpdate) -> None:
    """Show model preparation progress without changing the saved output."""
    tqdm.write(str(message), file=sys.stderr)


def index(
    max_chunk_size: int = MAX_CHUNK_SIZE,
    raw_directory: str = _RAW,
    index_directory: str = _PROCESSED,
) -> None:
    """Build an index from the corpus.

    Args:
        max_chunk_size: Maximum source span length in characters (1–2000).
        raw_directory: Directory containing the source files.
        index_directory: Directory for the generated SQLite database.
    """
    if (type(max_chunk_size) is not int
            or not 1 <= max_chunk_size <= MAX_CHUNK_SIZE):
        raise ValueError("max_chunk_size must be an integer from 1 to 2000")
    count = build_index(
        Path(raw_directory), Path(index_directory), max_chunk_size
    )
    print(f"Indexed {count} chunks under {index_directory}")


def search_one(
    query: str, k: int = 5, index_directory: str = _PROCESSED,
    output_path: str = f"{_OUTPUT}/search_results/single.json",
    snapshot_id: str | None = None, workspace: str = DEFAULT_WORKSPACE,
    algorithm: str = RetrievalAlgorithm.BM25,
) -> None:
    """Write ranked source spans for one question.

    Args:
        query: Question to look up.
        k: Maximum number of ranked spans.
        index_directory: Directory containing the SQLite database.
        output_path: Destination JSON file.
        snapshot_id: ID returned by import_repo.
        workspace: Directory containing managed snapshots.
        algorithm: Retrieval algorithm (tfidf, bm25, splade).
    """
    _validate_k(k)
    ranker = RetrievalAlgorithm(algorithm)
    if snapshot_id is not None:
        explorer = Explorer(RepositoryStore(Path(workspace)))
        _write_json(Path(output_path), explorer.query(
            snapshot_id, str(query), k, ranker, _progress,
        ))
        return
    question = UnansweredQuestion(question=str(query))
    with open_retriever(
        Path(index_directory), ranker, progress=_progress,
    ) as retrieve:
        row = _lookup(retrieve, question, k)
    _write_json(Path(output_path), StudentSearchResults(
        search_results=[row], k=k
    ))


def search_dataset(
    dataset_path: str, save_directory: str, k: int = 5,
    index_directory: str = _PROCESSED,
    algorithm: str = RetrievalAlgorithm.BM25,
) -> None:
    """Search an entire dataset and save results using its filename.

    Args:
        dataset_path: Input question dataset in JSON format.
        save_directory: Separate directory for the generated JSON.
        k: Maximum number of ranked spans per question.
        index_directory: Directory containing the SQLite database.
        algorithm: Retrieval algorithm (tfidf, bm25, splade).
    """
    _validate_k(k)
    ranker = RetrievalAlgorithm(algorithm)
    path = Path(dataset_path)
    output = _batch_output(path, save_directory)
    dataset = _read_json(path, RagDataset)
    with open_retriever(
        Path(index_directory), ranker, progress=_progress,
    ) as retrieve:
        rows = [
            _lookup(retrieve, question, k)
            for question in tqdm(dataset.rag_questions, desc="Searching")
        ]
    _write_json(output, StudentSearchResults(
        search_results=rows, k=k
    ))


def answer(
    query: str, k: int = 5, index_directory: str = _PROCESSED,
    raw_directory: str = _RAW, model: str = DEFAULT_MODEL,
    output_path: str = f"{_OUTPUT}/search_results_and_answer/single.json",
    snapshot_id: str | None = None, workspace: str = DEFAULT_WORKSPACE,
    algorithm: str = RetrievalAlgorithm.BM25,
) -> None:
    """Retrieve evidence and generate one answer locally.

    Args:
        query: Question to answer.
        k: Maximum number of ranked spans.
        index_directory: Directory containing the SQLite database.
        raw_directory: Directory containing the original source files.
        model: Hugging Face model name or local model directory.
        output_path: Destination JSON file.
        snapshot_id: ID returned by import_repo.
        workspace: Directory containing managed snapshots.
        algorithm: Retrieval algorithm (tfidf, bm25, splade).
    """
    _validate_k(k)
    ranker = RetrievalAlgorithm(algorithm)
    if snapshot_id is not None:
        explorer = Explorer(RepositoryStore(Path(workspace)))
        search_results = explorer.query(
            snapshot_id, str(query), k, ranker, _progress,
        )
        _write_json(Path(output_path), AnswerResults(
            snapshot_id=search_results.snapshot_id,
            question=search_results.question, sources=search_results.sources,
            answer=explorer.answer(search_results, Generator(model)),
        ))
        return
    question = UnansweredQuestion(question=str(query))
    with open_retriever(
        Path(index_directory), ranker, progress=_progress,
    ) as retrieve:
        row = _lookup(retrieve, question, k)
    generated = Generator(model, Path(raw_directory)).answer(row)
    _write_json(Path(output_path), StudentSearchResultsAndAnswer(
        search_results=[generated], k=k
    ))


def answer_dataset(
    student_search_results_path: str, save_directory: str,
    raw_directory: str = _RAW, model: str = DEFAULT_MODEL,
    batch_size: int = 4,
) -> None:
    """Generate answers from previously saved batch search results.

    Args:
        student_search_results_path: JSON output from search_dataset.
        save_directory: Separate directory for the generated JSON.
        raw_directory: Directory containing the original source files.
        model: Hugging Face model name or local model directory.
        batch_size: Number of questions grouped into each model call.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    path = Path(student_search_results_path)
    output = _batch_output(path, save_directory)
    results = _read_json(path, StudentSearchResults)
    generator = Generator(model, Path(raw_directory))
    rows: list[MinimalAnswer] = []
    with tqdm(total=len(results.search_results), desc="Answering") as progress:
        for batch in batched(results.search_results, batch_size):
            rows.extend(generator.answer_many(batch))
            progress.update(len(batch))
    _write_json(
        output,
        StudentSearchResultsAndAnswer(search_results=rows, k=results.k),
    )


def evaluate(
    student_search_results_path: str, dataset_path: str
) -> None:
    """Report local recall against the answered question dataset.

    Args:
        student_search_results_path: JSON output from search_dataset.
        dataset_path: Ground-truth dataset containing reference source spans.
    """
    results = _read_json(
        Path(student_search_results_path), StudentSearchResults
    )
    references = _read_json(Path(dataset_path), ReferenceDataset)
    cutoffs = sorted(
        cutoff for cutoff in {1, 3, 5, 10, results.k} if cutoff <= results.k
    )
    scores = recall(results, references, cutoffs)
    print("  ".join(
        f"Recall@{cutoff}: {score:.3f}" for cutoff, score in scores.items()
    ))


def import_repo(
    source: str, ref: str | None = None, workspace: str = DEFAULT_WORKSPACE,
) -> None:
    """Import a local folder or public GitHub URL and print its snapshot."""
    store = RepositoryStore(Path(workspace))
    snapshot = store.import_source(
        str(source), ref, lambda step: print(step, file=sys.stderr),
    )
    print(snapshot.model_dump_json(indent=2))


def serve(
    port: int = 8000, workspace: str = DEFAULT_WORKSPACE,
    model: str = DEFAULT_MODEL,
) -> None:
    """Start the repository explorer on the local machine."""
    from web.server import serve as serve_web

    serve_web(Path(workspace), model, port)


def main() -> None:
    """Dispatch public commands and report failures without tracebacks."""
    try:
        fire.Fire({
            "index": index,
            "search": search_one,
            "search_dataset": search_dataset,
            "answer": answer,
            "answer_dataset": answer_dataset,
            "evaluate": evaluate,
            "import_repo": import_repo,
            "serve": serve,
        })
    except (ImportError, OSError, RuntimeError, sqlite3.Error, ValueError,
            TypeError, OverflowError, KeyError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
