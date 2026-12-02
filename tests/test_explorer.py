"""Regression tests for repository snapshots and browser-facing search."""

import subprocess
from pathlib import Path
from time import monotonic, sleep
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.explorer import Explorer
from src.generation import GeneratedAnswer, Generator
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
    frontend = tmp_path / "dist"
    static = frontend / "assets"
    static.mkdir(parents=True)
    (frontend / "index.html").write_text(
        '<script src="/assets/app.js"></script>', encoding="utf-8",
    )
    (static / "app.js").write_text("export {};", encoding="utf-8")
    monkeypatch.setattr("web.server._DIST", frontend)
    app = create_app(tmp_path / "workspace", generator=_Engine("test"))
    with TestClient(app, base_url="http://localhost") as client:
        home = client.get("/")
        assert home.status_code == 200 and "/assets/app.js" in home.text
        assert client.get("/assets/app.js").text == "export {};"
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
        snapshot = imported["result"]
        assert snapshot["files"] == 1
        assert snapshot["commit"] == _git(upstream, "rev-parse", "release")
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
        hit = search["sources"][0]
        assert f"/blob/{snapshot['commit']}/story.ts#L1" in hit["url"]
        file = client.get(f"{location}/files/{hit['file_id']}").json()
        assert file["text"].startswith("export function daylight")
        assert client.get(f"{location}/files/unknown").status_code == 404
        definitions = client.get(f"{location}/symbols?name=daylight").json()
        assert definitions[0]["kind"] == "function"

        query["generate"] = True
        result = client.post(f"{location}/questions", json=query).json()
        answer = _job(client, result["job_id"])
        assert answer["state"] == "ready"
        assert answer["result"]["evidence"] == {"1": hit["id"]}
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
