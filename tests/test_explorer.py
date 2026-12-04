"""Regression tests for repository snapshots and browser-facing search."""

import json
import subprocess
import sys
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from typing import Any

import pytest
from fastapi.testclient import TestClient

from benchmarks import vite_generation
from benchmarks.vite import Benchmark, Question
from src.explorer import Explorer, SearchResults
from src.generation import ANSWER_MODELS, DEFAULT_MODEL, GeneratedAnswer
from src.generation import Generator
from src.index import build_index, open_retriever
from src.models import RetrievalAlgorithm
from src.repositories import RepositoryStore
from web.server import create_app


def _git(root: Path, *args: str) -> str:
    """Run Git against an isolated fixture."""
    process = subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=Tests",
         "-c", "user.email=tests@example.com", *args],
        capture_output=True, text=True, check=True,
    )
    return process.stdout.strip()


def test_working_tree_snapshot(tmp_path: Path) -> None:
    """Import dirty tracked and new files with stable source snapshots."""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    (root / ".gitignore").write_text("ignored.py\n", encoding="utf-8")
    source = root / "tracked.py"
    source.write_text("original_revision = True\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "Initial")
    source.write_text("dirty_revision = True\n", encoding="utf-8")
    (root / "fresh.ts").write_text("export const fresh = 4", encoding="utf-8")
    (root / "ignored.py").write_text("ignored_secret", encoding="utf-8")
    (root / "linked.py").symlink_to(source)
    (root / "loop.py").symlink_to("loop.py")
    store = RepositoryStore(root / "workspace")
    first = store.import_source(str(root))
    assert first.files == 2
    assert store.import_source(str(root)).id == first.id
    explorer = Explorer(store)
    hits = explorer.query(first.id, "dirty_revision", 5).sources
    assert {hit.file_path for hit in hits} == {"tracked.py"}
    assert not explorer.query(first.id, "ignored_secret", 5).sources
    source.write_text("latest_revision = True\n", encoding="utf-8")
    second = store.import_source(str(root))
    assert second.id != first.id
    assert {row.id for row in store.list()} == {first.id, second.id}
    old_file = explorer.file(first.id, hits[0].file_id)
    assert old_file.text == "dirty_revision = True\n"


def test_plain_folder_and_failed_import(tmp_path: Path) -> None:
    """Respect nested ignore rules and avoid publishing failed imports."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".gitignore").write_text("*.py\n!save.py\n", encoding="utf-8")
    (root / "save.py").write_text("kept = 1", encoding="utf-8")
    (root / "omit.py").write_text("omitted = 2", encoding="utf-8")
    nested = root / "nested"
    nested.mkdir()
    (nested / ".gitignore").write_text("!other.py\n", encoding="utf-8")
    (nested / "other.py").write_text("other = 3", encoding="utf-8")
    store = RepositoryStore(root / "workspace")
    snapshot = store.import_source(str(root))
    assert snapshot.files == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="No supported"):
        store.import_source(str(empty))
    assert store.list() == [snapshot]


def test_symbol_navigation(tmp_path: Path) -> None:
    """Read exact Unicode/CRLF source spans in all supported parsers."""
    root = tmp_path / "repo"
    root.mkdir()
    files = {
        "logic.py": "# ☕ café\r\ndef café():\r\n    return 1\r\n",
        "other.py": "from logic import café\ncafé()\n",
        "logic.js": 'const unicode = "☕";\r\nexport function greet() {}\r\n',
        "other.jsx": 'import {greet} from "./logic";\ngreet();\n',
        "logic.ts": "export interface Widget {}\nexport function get() {}",
        "other.tsx": "const view = () => <Widget />;",
        "shadow.ts": "export interface Widget {}",
        "broken.py": "def selectable_broken(\n",
    }
    for path, source in files.items():
        (root / path).write_bytes(source.encode())
    store = RepositoryStore(tmp_path / "workspace")
    snapshot = store.import_source(str(root))
    explorer = Explorer(store)
    expected = {
        "café": ("logic.py", 2, "other.py"),
        "greet": ("logic.js", 2, "other.jsx"),
        "Widget": ("logic.ts", 1, "other.tsx"),
    }
    for symbol, (filename, line, reference) in expected.items():
        definitions = explorer.symbols(snapshot.id, symbol, False)
        match = next(hit for hit in definitions if hit.file_path == filename)
        assert match.start_line == match.end_line == line
        assert match.excerpt == symbol
        assert files[filename][
            match.first_character_index:match.last_character_index
        ] == symbol
        refs = explorer.symbols(snapshot.id, symbol, True)
        assert reference in {hit.file_path for hit in refs}
    assert len(explorer.symbols(snapshot.id, "Widget", False)) == 2
    matches = explorer.query(snapshot.id, "selectable_broken", 1).sources
    assert matches[0].file_path == "broken.py"


def test_tfidf_ranking_and_rebuild(tmp_path: Path) -> None:
    """Score by cosine similarity and invalidate postings after reindexing."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    first, second = corpus / "first.txt", corpus / "second.txt"
    first.write_text("solar solar solar", encoding="utf-8")
    second.write_text("solar lunar lunar lunar lunar", encoding="utf-8")
    index = tmp_path / "index"
    build_index(corpus, index, 2000)
    with open_retriever(index, RetrievalAlgorithm.TFIDF) as retrieve:
        assert retrieve("solar", 1)[0].file_path.endswith("first.txt")
        assert retrieve("lunar", 1)[0].file_path.endswith("second.txt")
        assert retrieve("unseen", 1) == []
        assert retrieve("solar", 0) == []
    first.write_text("stellar stellar stellar", encoding="utf-8")
    build_index(corpus, index, 2000)
    with open_retriever(index, RetrievalAlgorithm.TFIDF) as retrieve:
        assert len(retrieve("solar", 5)) == 1
        assert retrieve("stellar", 1)[0].file_path.endswith("first.txt")


class _Engine(Generator):
    """Generate predictable answers or an error for background job tests."""

    def generate(self, question: str, excerpts: list[str]) -> GeneratedAnswer:
        if "fail" in question:
            raise RuntimeError("Model unavailable")
        return GeneratedAnswer("See the definition [1].", [0])


def _job(client: TestClient, job_id: str) -> dict[str, Any]:
    """Wait briefly for a test job to publish its outcome."""
    end = monotonic() + 5
    while monotonic() < end:
        result: dict[str, Any] = client.get(f"/api/jobs/{job_id}").json()
        if result["state"] in {"ready", "failed"}:
            return result
        sleep(0.01)
    raise AssertionError("Background test job did not finish")


def test_hosted_demo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the snapshot read-only and return answers in one request."""
    cache = tmp_path / "cache"
    monkeypatch.setattr("web.server.gettempdir", lambda: str(cache))
    source = tmp_path / "fixture"
    source.mkdir()
    (source / "story.py").write_text("def daylight(): return True\n")
    workspace = tmp_path / "workspace"
    snapshot = RepositoryStore(workspace).import_source(str(source))
    model = "alibaba/qwen-3-14b"
    app = create_app(workspace, model, demo_generator=_Engine(model))
    with TestClient(app, base_url="http://raglens.example") as client:
        settings = client.get("/api/settings").json()
        assert settings["read_only"] and settings["models"] == [model]
        assert set(settings["algorithms"]) == {"bm25", "tfidf"}
        assert client.get("/api/snapshots").json() == [snapshot.model_dump()]
        base = f"/api/snapshots/{snapshot.id}"
        assert client.delete(base).status_code == 403
        assert client.post(
            "/api/imports", json={"url": "https://github.com/example/fixture"},
        ).status_code == 403
        for option in ({"model": DEFAULT_MODEL}, {"algorithm": "splade"}):
            assert client.post(
                f"{base}/questions", json={"question": "daylight", **option},
            ).status_code == 422
        result = client.post(
            f"{base}/questions",
            json={"question": "daylight", "algorithm": "tfidf"},
            headers={"Origin": "https://raglens.example"},
        ).json()
        assert result["job_id"] is None
        assert result["answer"]["model"] == model
        hit = result["sources"][0]
        assert result["answer"]["evidence"] == {"1": hit["id"]}
        with client.stream(
            "POST", f"{base}/questions",
            json={
                "question": "daylight", "algorithm": "tfidf", "stream": True,
            },
        ) as response:
            assert response.status_code == 200
            assert response.headers["content-type"] == "application/x-ndjson"
            ranked, completed = map(json.loads, response.iter_lines())
        assert ranked["sources"] == result["sources"]
        assert ranked["answer_model"] == model
        assert ranked["answer"] is None
        assert completed == result
        assert not (
            workspace / "snapshots" / snapshot.id / "tfidf.sqlite3"
        ).exists()


def test_web_import_and_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drive background import, search, answers and file retrieval offline."""
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "-qb", "main")
    (upstream / "story.ts").write_text(
        "export function daylight() { return true }\n", encoding="utf-8"
    )
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-qm", "Label")
    _git(upstream, "tag", "release")
    (upstream / "later.ts").write_text(
        "export const new_file = 2", encoding="utf-8"
    )
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-qm", "Default branch advances")

    def fetch(url: str, ref: str | None, checkout: Path) -> str:
        assert url == "https://github.com/example/fixture"
        command = ["git", "clone", "--quiet", "--no-checkout"]
        if ref:
            command.append(f"--branch={ref}")
        subprocess.run([*command, str(upstream), str(checkout)], check=True)
        return _git(checkout, "rev-parse", "HEAD")

    monkeypatch.setattr("src.repositories._fetch", fetch)

    def encode(texts: list[str]) -> list[list[tuple[str, float]]]:
        """Give related words the same learned dimension for this fixture."""
        return [
            [("42", 1.0)] if "daylight" in text or text == "sunshine" else []
            for text in texts
        ]

    monkeypatch.setattr("src.sparse._splade_model", lambda: None)
    monkeypatch.setattr("src.sparse.splade_encode", encode)
    frontend = tmp_path / "dist"
    static = frontend / "assets"
    static.mkdir(parents=True)
    (frontend / "index.html").write_text(
        '<script src="/assets/app.js"></script>', encoding="utf-8",
    )
    (static / "app.js").write_text("export {};", encoding="utf-8")
    monkeypatch.setattr("web.server._DIST", frontend)
    custom_model = str(tmp_path / "local-model")
    started_models: list[str] = []

    def make_engine(model: str) -> Generator:
        started_models.append(model)
        return _Engine(model)

    monkeypatch.setattr("web.server.Generator", make_engine)
    app = create_app(tmp_path / "workspace", custom_model)
    with TestClient(app, base_url="http://localhost") as client:
        home = client.get("/")
        assert home.status_code == 200 and "/assets/app.js" in home.text
        assert client.get("/assets/app.js").text == "export {};"
        settings = client.get("/api/settings").json()
        assert settings["model"] == custom_model
        assert settings["models"] == [custom_model, *ANSWER_MODELS]
        endpoint = "/api/imports"
        url = "https://github.com/example/fixture"
        invalid = client.post(endpoint, json={"url": "file:///tmp"})
        assert invalid.status_code == 422
        response = client.post(
            endpoint, json={"url": url},
            headers={"Origin": "https://other.example"},
        )
        assert response.status_code == 403
        response = client.post(endpoint, json={"url": url, "ref": "release"})
        assert response.status_code == 202
        imported = _job(client, response.json()["job_id"])
        assert imported["state"] == "ready"
        assert imported["import_stage"] == "saving"
        snapshot = imported["result"]
        assert snapshot["files"] == 1
        assert snapshot["commit"] == _git(upstream, "rev-parse", "release")
        repeated = client.post(endpoint, json={"url": url, "ref": "release"})
        reused = _job(client, repeated.json()["job_id"])
        assert reused["result"] == snapshot
        assert reused["import_stage"] == "reading"
        default = client.post(endpoint, json={"url": url}).json()
        current = _job(client, default["job_id"])["result"]
        assert current["files"] == 2 and current["id"] != snapshot["id"]
        missing = client.post(endpoint, json={"url": url, "ref": "missing"})
        assert _job(client, missing.json()["job_id"])["state"] == "failed"
        assert len(client.get("/api/snapshots").json()) == 2

        location = f"/api/snapshots/{snapshot['id']}"
        query = {"question": "daylight", "generate": False}
        search = client.post(f"{location}/questions", json=query).json()
        assert search["job_id"] is None
        assert search["answer_model"] is None
        hit = search["sources"][0]
        assert f"/blob/{snapshot['commit']}/story.ts#L1" in hit["url"]
        file = client.get(f"{location}/files/{hit['file_id']}").json()
        assert file["text"].startswith("export function daylight")
        assert client.get(f"{location}/files/unknown").status_code == 404
        definitions = client.get(f"{location}/symbols?name=daylight").json()
        assert definitions[0]["kind"] == "function"

        endpoint = f"{location}/questions"
        largest = client.post(endpoint, json={**query, "k": 30})
        assert largest.status_code == 200
        assert largest.json()["sources"] == [hit]
        for k in (4, 31):
            outside_range = client.post(endpoint, json={**query, "k": k})
            assert outside_range.status_code == 422
        tfidf = client.post(endpoint, json={**query, "algorithm": "tfidf"})
        assert tfidf.json()["sources"] == [hit]
        invalid = client.post(endpoint, json={**query, "algorithm": "unknown"})
        assert invalid.status_code == 422
        invalid_model = client.post(
            endpoint, json={**query, "model": "unknown"},
        )
        assert invalid_model.status_code == 422
        selected = ANSWER_MODELS[1]
        skipped = client.post(endpoint, json={**query, "model": selected})
        assert skipped.json()["job_id"] is None
        empty = client.post(endpoint, json={
            "question": "unfindableword", "model": selected,
        })
        assert empty.json()["job_id"] is None
        assert started_models == [custom_model]
        for generate in (False, True):
            response = client.post(endpoint, json={
                "question": "sunshine", "algorithm": "splade",
                "generate": generate,
            })
            ranked = _job(client, response.json()["retrieval_job_id"])
            assert ranked["state"] == "ready"
            assert ranked["result"]["sources"] == [hit]
            answer_id = ranked["result"]["job_id"]
            if generate:
                assert _job(client, answer_id)["result"]["evidence"] == {
                    "1": hit["id"],
                }
            else:
                assert answer_id is None

        query["generate"] = True
        result = client.post(f"{location}/questions", json=query).json()
        answer = _job(client, result["job_id"])
        assert answer["state"] == "ready"
        assert answer["result"]["evidence"] == {"1": hit["id"]}
        assert answer["result"]["model"] == custom_model
        for model in (selected, selected, DEFAULT_MODEL, selected):
            switched = client.post(endpoint, json={**query, "model": model})
            payload = switched.json()
            assert payload["answer_model"] == model
            job = _job(client, payload["job_id"])
            assert job["state"] == "ready"
            assert job["result"]["model"] == model
            assert job["result"]["evidence"] == {"1": hit["id"]}
        assert started_models == [
            custom_model, selected, DEFAULT_MODEL, selected,
        ]
        query["question"] = "daylight fail"
        result = client.post(f"{location}/questions", json=query).json()
        assert result["sources"]
        failed = _job(client, result["job_id"])
        assert failed["state"] == "failed"
        assert failed["message"] == "Model unavailable"

        response = client.delete(
            location, headers={"Origin": "https://other.example"},
        )
        assert response.status_code == 403
        assert client.delete("/api/snapshots/unknown").status_code == 404
        response = client.delete(location)
        assert response.status_code == 200
        assert response.json() == {"id": snapshot["id"]}
        assert client.get("/api/snapshots").json() == [current]
        stored = tmp_path / "workspace" / "snapshots" / snapshot["id"]
        assert not stored.exists()
        assert (upstream / "story.ts").is_file()
        response = client.get(f"{location}/files/{hit['file_id']}")
        assert response.status_code == 404
        assert client.delete(location).status_code == 404


def test_splade_index_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Publish completed batches during a cold build and reuse the index."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for index in range(9):
        (corpus / f"sample{index}.txt").write_text(
            f"Daylight example {index}\n", encoding="utf-8",
        )
    workspace = tmp_path / "workspace"
    snapshot = RepositoryStore(workspace).import_source(str(corpus))
    second_batch, release = Event(), Event()
    encoded: list[str] = []

    def encode(texts: list[str]) -> list[list[tuple[str, float]]]:
        encoded.extend(texts)
        if len(encoded) == 9:
            second_batch.set()
            assert release.wait(5)
        return [[("42", 1.0)] for _ in texts]

    monkeypatch.setattr("src.sparse._splade_model", lambda: None)
    monkeypatch.setattr("src.sparse.splade_encode", encode)
    app = create_app(workspace)
    with TestClient(app, base_url="http://localhost") as client:
        payload = {"question": "daylight", "algorithm": "splade",
                   "generate": False}
        endpoint = f"/api/snapshots/{snapshot.id}/questions"
        job_id = client.post(endpoint, json=payload).json()["retrieval_job_id"]
        try:
            assert second_batch.wait(5)
            job = client.get(f"/api/jobs/{job_id}").json()
            assert job["state"] == "running"
            assert job["progress"] == {"completed": 8, "total": 9}
            assert "8 / 9" in job["message"]
        finally:
            release.set()
        ready = _job(client, job_id)
        assert ready["state"] == "ready" and ready["progress"] is None
        warm = client.post(endpoint, json=payload).json()
        warm_id = warm["retrieval_job_id"]
        assert _job(client, warm_id)["result"] == ready["result"]
        assert encoded.count("daylight") == 2 and len(encoded) == 11


def test_generation_benchmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Share ranked evidence across checkpoints and report prompt citations."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "cache.txt").write_text(
        "Cache configuration\n", encoding="utf-8",
    )
    store = RepositoryStore(tmp_path / "workspace")
    snapshot = store.import_source(str(corpus))
    explorer = Explorer(store)
    fixture = Benchmark(commit="pinned", questions=[
        Question(group="docs", path="cache.txt", start=1, end=1,
                 question="Cache configuration"),
        Question(group="docs", path="cache.txt", start=1, end=1,
                 question="Unfindableword"),
    ])
    queries: list[str] = []
    inputs: dict[str, list[list[str]]] = {}
    original_query = explorer.query

    def query(
        snapshot_id: str, question: str, k: int, algorithm: RetrievalAlgorithm,
    ) -> SearchResults:
        assert k == 5 and algorithm == RetrievalAlgorithm.BM25
        queries.append(question)
        return original_query(snapshot_id, question, k, algorithm)

    class BenchmarkEngine(_Engine):
        def generate(
            self, question: str, excerpts: list[str],
        ) -> GeneratedAnswer:
            inputs.setdefault(self.model_name, []).append(excerpts)
            evidence = [0] if excerpts else []
            return GeneratedAnswer("Answer", evidence, len(excerpts))

    report_file = tmp_path / "out" / "benchmark.json"
    monkeypatch.setattr(
        vite_generation, "load_benchmark",
        lambda _: (explorer, snapshot, fixture),
    )
    monkeypatch.setattr(explorer, "query", query)
    monkeypatch.setattr(vite_generation, "Generator", BenchmarkEngine)
    monkeypatch.setattr(
        sys, "argv", ["vite_generation", "--output", str(report_file)],
    )
    vite_generation.main()

    report = vite_generation.GenerationReport.model_validate_json(
        report_file.read_bytes()
    )
    assert queries == [row.question for row in fixture.questions]
    assert [run.model for run in report.runs] == list(ANSWER_MODELS)
    ranked = report.questions[0]
    hit = ranked.search.sources[0]
    assert ranked.reference_excerpt == "Cache configuration\n"
    for run in report.runs:
        assert inputs[run.model] == inputs[DEFAULT_MODEL]
        assert run.answers[0].answer.evidence == {1: hit.id}
        assert run.answers[1].answer.evidence == {}
        assert run.warm_median_ms == run.answers[0].elapsed_ms
