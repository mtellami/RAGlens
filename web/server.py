"""Local HTTP interface for repository snapshots and source exploration."""

import logging
import sqlite3
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from tempfile import gettempdir
from threading import Lock
from typing import Literal
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src.explorer import (
    Explorer,
    RepositoryAnswer,
    SearchResults,
    SourceFile,
    SourceLocation,
    SymbolLocation,
)
from src.generation import (
    ANSWER_MODELS, DEFAULT_MODEL, AnswerGenerator, Generator,
)
from src.models import ImportStage, ProgressReporter, ProgressUpdate
from src.models import RetrievalAlgorithm
from src.models import SpladeIndexProgress
from src.repositories import RepositoryStore, Snapshot, github_url

_DIST = Path(__file__).parent / "frontend" / "dist"
_LOG = logging.getLogger(__name__)


class ModelAnswer(RepositoryAnswer):
    """An answer attributed to the model used in the background job."""

    model: str


class RankedQuestion(BaseModel):
    """Evidence and an optional answer or answer job."""

    sources: list[SourceLocation]
    job_id: str | None = None
    generation_error: str | None = None
    answer_model: str | None = None
    answer: ModelAnswer | None = None


class AppSettings(BaseModel):
    """Controls and options available to the browser."""

    model: str
    models: list[str]
    sqlite_version: str
    read_only: bool
    algorithms: list[RetrievalAlgorithm]


JobResult = Snapshot | ModelAnswer | RankedQuestion


class Job(BaseModel):
    """Progress and outcome of a local background operation."""

    id: str
    state: Literal["queued", "running", "ready", "failed"] = "queued"
    message: str = "Queued"
    progress: SpladeIndexProgress | None = None
    import_stage: ImportStage | None = None
    result: JobResult | None = None


class Jobs:
    """Keep recent jobs from one bounded worker available to the browser."""

    def __init__(self) -> None:
        """Create a worker for sequential CPU or import work."""
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.items: dict[str, Job] = {}
        self.lock = Lock()

    def _update(self, job_id: str, **values: object) -> None:
        """Replace job state so readers always see one consistent version."""
        with self.lock:
            self.items[job_id] = self.items[job_id].model_copy(update=values)

    def _run(
        self, job_id: str, work: Callable[[ProgressReporter], JobResult],
    ) -> None:
        """Run a queued operation and keep a useful failure message."""
        def progress(update: ProgressUpdate) -> None:
            counts = (
                update if isinstance(update, SpladeIndexProgress) else None
            )
            stage = update if isinstance(update, ImportStage) else None
            self._update(
                job_id, message=str(update), progress=counts,
                import_stage=stage,
            )

        self._update(job_id, state="running", message="Running")
        try:
            result = work(progress)
        except Exception as error:
            _LOG.exception("RAGlens job failed")
            self._update(job_id, state="failed", message=str(error)[:4000],
                         progress=None)
        else:
            self._update(job_id, state="ready", message="Ready", result=result,
                         progress=None)

    def start(
        self, work: Callable[[ProgressReporter], JobResult],
    ) -> str:
        """Submit a job without blocking the HTTP request."""
        with self.lock:
            pending = sum(
                job.state in {"queued", "running"}
                for job in self.items.values()
            )
            if pending >= 8:
                raise HTTPException(429, "Job queue full. Try again shortly.")
            if len(self.items) >= 128:
                oldest = next(key for key, job in self.items.items()
                              if job.state in {"ready", "failed"})
                del self.items[oldest]
            job_id = uuid4().hex
            self.items[job_id] = Job(id=job_id)
        self.pool.submit(self._run, job_id, work)
        return job_id

    def get(self, job_id: str) -> Job | None:
        """Return a job's most recent published state."""
        with self.lock:
            return self.items.get(job_id)


class ImportRequest(BaseModel):
    """A public remote and its optional Git branch or tag."""

    url: str = Field(min_length=1, max_length=500)
    ref: str | None = Field(default=None, max_length=250)


class QuestionRequest(BaseModel):
    """A query and its optional answer model."""

    question: str = Field(min_length=1, max_length=4000)
    generate: bool = True
    k: int = Field(default=5, ge=5, le=30)
    algorithm: RetrievalAlgorithm = RetrievalAlgorithm.BM25
    model: str | None = None
    stream: bool = False


def create_app(
    workspace: Path, model: str = DEFAULT_MODEL,
    *, generator: AnswerGenerator | None = None,
    demo_generator: AnswerGenerator | None = None,
) -> FastAPI:
    """Construct the local or hosted app around a snapshot workspace."""
    demo = demo_generator is not None
    store = RepositoryStore(workspace)
    explorer = Explorer(
        store,
        cache_directory=Path(gettempdir()) / "raglens" if demo else None,
    )
    models = [model] if demo else list(dict.fromkeys((model, *ANSWER_MODELS)))
    algorithms = list(RetrievalAlgorithm)
    if demo:
        algorithms.remove(RetrievalAlgorithm.SPLADE)
    engine_model = model
    engine = generator if generator is not None else Generator(model)
    imports, retrievals, answers = Jobs(), Jobs(), Jobs()
    snapshot_access = Lock()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            imports.pool.shutdown(cancel_futures=True)
            retrievals.pool.shutdown(cancel_futures=True)
            answers.pool.shutdown(cancel_futures=True)

    app = FastAPI(title="RAGlens", lifespan=lifespan)
    if not demo:
        app.add_middleware(
            TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"]
        )
    assets = _DIST / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    def check_origin(request: Request) -> None:
        """Allow browser requests from the same origin."""
        origin = request.headers.get("origin")
        allowed = {f"{request.url.scheme}://{request.url.netloc}"}
        if demo:
            allowed.add(f"https://{request.url.netloc}")
        if origin and origin not in allowed:
            raise HTTPException(403, "Use the RAGlens interface")

    @app.get("/", response_class=FileResponse)
    def home() -> FileResponse:
        index = _DIST / "index.html"
        if not index.is_file():
            raise HTTPException(503, "Build the frontend with make web")
        cache_control = "no-store" if demo else "no-cache"
        return FileResponse(index, headers={"Cache-Control": cache_control})

    @app.get("/api/snapshots")
    def snapshots() -> list[Snapshot]:
        return store.list()

    @app.get("/api/settings")
    def settings() -> AppSettings:
        return AppSettings(
            model=model, models=models, sqlite_version=sqlite3.sqlite_version,
            read_only=demo, algorithms=algorithms,
        )

    @app.delete("/api/snapshots/{snapshot_id}")
    def delete_snapshot(snapshot_id: str, request: Request) -> dict[str, str]:
        if demo:
            raise HTTPException(403, "The demo repository is read-only")
        check_origin(request)
        try:
            with snapshot_access:
                store.delete(snapshot_id)
        except KeyError as error:
            raise HTTPException(404, "Snapshot not found") from error
        except OSError as error:
            _LOG.exception("Snapshot deletion failed")
            raise HTTPException(500, "Could not delete snapshot") from error
        return {"id": snapshot_id}

    @app.post("/api/imports", status_code=202)
    def import_repo(body: ImportRequest, request: Request) -> dict[str, str]:
        if demo:
            raise HTTPException(403, "The demo repository is read-only")
        check_origin(request)
        try:
            url = github_url(body.url.strip())
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        ref = body.ref.strip() if body.ref else None
        job_id = imports.start(
            lambda step: store.import_source(url, ref, step)
        )
        return {"job_id": job_id}

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str) -> Job:
        result = imports.get(job_id) or retrievals.get(job_id)
        result = result or answers.get(job_id)
        if result is None:
            raise HTTPException(404, "Job not found")
        return result

    def generate_answer(
        results: SearchResults, selected_model: str,
    ) -> ModelAnswer:
        nonlocal engine, engine_model
        if engine_model != selected_model:
            engine = Generator(selected_model)
            engine_model = selected_model
        answer = explorer.answer(results, engine)
        return ModelAnswer(model=selected_model, **answer.model_dump())

    def retrieve_question(
        snapshot_id: str, body: QuestionRequest,
        progress: ProgressReporter | None = None,
    ) -> SearchResults:
        with (nullcontext() if body.algorithm == RetrievalAlgorithm.SPLADE
              else snapshot_access):
            return explorer.query(
                snapshot_id, body.question, body.k, body.algorithm, progress,
            )

    def answer_demo(
        results: SearchResults, selected_model: str,
        generator: AnswerGenerator, ranked: RankedQuestion,
    ) -> RankedQuestion:
        try:
            answer = explorer.answer(results, generator)
            ranked.answer = ModelAnswer(
                model=selected_model, **answer.model_dump(),
            )
        except RuntimeError as error:
            ranked.generation_error = str(error)
        return ranked

    def stream_demo(
        results: SearchResults, selected_model: str,
        generator: AnswerGenerator,
    ) -> Iterator[str]:
        ranked = RankedQuestion(sources=results.sources)
        if results.sources:
            ranked.answer_model = selected_model
        yield ranked.model_dump_json() + "\n"
        if results.sources:
            answer_demo(results, selected_model, generator, ranked)
        yield ranked.model_dump_json() + "\n"

    def rank_question(
        snapshot_id: str, body: QuestionRequest, selected_model: str,
        progress: ProgressReporter | None = None,
    ) -> RankedQuestion:
        results = retrieve_question(snapshot_id, body, progress)
        ranked = RankedQuestion(sources=results.sources)
        if not body.generate or not results.sources:
            return ranked
        if demo_generator is not None:
            ranked.answer_model = selected_model
            return answer_demo(results, selected_model, demo_generator, ranked)

        def generate(step: ProgressReporter) -> ModelAnswer:
            step(f"Generating answer with {selected_model}…")
            return generate_answer(results, selected_model)

        try:
            ranked.job_id = answers.start(generate)
            ranked.answer_model = selected_model
        except HTTPException as error:
            ranked.generation_error = error.detail
        return ranked

    @app.post(
        "/api/snapshots/{snapshot_id}/questions",
        response_model=RankedQuestion | dict[str, str],
    )
    def question(
        snapshot_id: str, body: QuestionRequest, request: Request,
    ) -> RankedQuestion | dict[str, str] | StreamingResponse:
        check_origin(request)
        if not body.question.strip():
            raise HTTPException(422, "Enter a question or search query")
        selected_model = model if body.model is None else body.model
        if selected_model not in models:
            raise HTTPException(422, "Select an available answer model")
        if body.algorithm not in algorithms:
            raise HTTPException(422, "Select an available ranking algorithm")
        try:
            if body.stream and body.generate and demo_generator is not None:
                results = retrieve_question(snapshot_id, body)
                return StreamingResponse(
                    stream_demo(results, selected_model, demo_generator),
                    media_type="application/x-ndjson",
                    headers={"Cache-Control": "no-store"},
                )
            if body.algorithm == RetrievalAlgorithm.SPLADE:
                store.get(snapshot_id)
                return {"retrieval_job_id": retrievals.start(
                    lambda step: rank_question(
                        snapshot_id, body, selected_model, step,
                    )
                )}
            return rank_question(snapshot_id, body, selected_model)
        except KeyError as error:
            raise HTTPException(404, "Snapshot not found") from error
        except (OSError, ValueError, sqlite3.Error) as error:
            _LOG.exception("Retrieval failed")
            raise HTTPException(503, str(error)) from error

    @app.get("/api/snapshots/{snapshot_id}/files/{file_id}")
    def source(snapshot_id: str, file_id: str) -> SourceFile:
        try:
            with snapshot_access:
                return explorer.file(snapshot_id, file_id)
        except KeyError as error:
            raise HTTPException(404, "Source file not found") from error

    @app.get("/api/snapshots/{snapshot_id}/symbols")
    def symbols(
        snapshot_id: str, name: str, references: bool = False,
    ) -> list[SymbolLocation]:
        try:
            with snapshot_access:
                return explorer.symbols(snapshot_id, name, references)
        except KeyError as error:
            raise HTTPException(404, "Snapshot not found") from error

    return app


def serve(workspace: Path, model: str, port: int) -> None:
    """Run the local browser interface on loopback."""
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("port must be an integer from 1 to 65535")
    uvicorn.run(create_app(workspace, model), host="127.0.0.1", port=port)
