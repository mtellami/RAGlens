"""Stage the public vLLM snapshot and runtime files for Vercel."""

import argparse
import gzip
import shutil
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from src.index import INDEX_NAME
from src.repositories import RepositoryStore

_ROOT = Path(__file__).resolve().parent.parent
_SOURCE = "https://github.com/vllm-project/vllm"
_TAG = "v0.10.1"
_COMMIT = "aab549870df50edf0512f0a59b574f692f546465"
_LOCAL_DEPENDENCIES = {"fire", "torch", "transformers"}


def stage_demo(destination: Path) -> None:
    """Stage public data, runtime code, and dependencies for deployment."""
    frontend = _ROOT / "web/frontend/dist"
    if not (frontend / "index.html").is_file():
        raise ValueError("Build the frontend first with make web-build.")
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copytree(
        _ROOT / "src", destination / "src",
        ignore=shutil.ignore_patterns(
            "__pycache__", "__main__.py", "evaluation.py",
        ),
    )
    web = destination / "web"
    shutil.copytree(frontend, web / "frontend/dist")
    for file in ("__init__.py", "server.py", "demo.py", "demo_assets.py"):
        shutil.copyfile(_ROOT / "web" / file, web / file)
    shutil.copyfile(_ROOT / ".python-version", destination / ".python-version")
    config = tomllib.loads((_ROOT / "pyproject.toml").read_text())
    dependencies = [
        dependency for dependency in config["project"]["dependencies"]
        if dependency.split(">=", 1)[0] not in _LOCAL_DEPENDENCIES
    ]
    dependencies.append("llama-cpp-python==0.3.16")
    (destination / "requirements.txt").write_text(
        "\n".join(dependencies) + "\n", encoding="utf-8",
    )
    templates = _ROOT / "web/vercel"
    for file in ("app.py", "vercel.json"):
        shutil.copyfile(templates / file, destination / file)

    with TemporaryDirectory() as directory:
        store = RepositoryStore(Path(directory))
        snapshot = store.import_source(_SOURCE, _TAG)
        if snapshot.commit != _COMMIT:
            raise ValueError(f"{_TAG} no longer points to {_COMMIT}.")
        source = store.directory(snapshot.id)
        target = destination / "demo_workspace/snapshots" / snapshot.id
        shutil.copytree(source / "source", target / "source")
        shutil.copyfile(source / "metadata.json", target / "metadata.json")
        with ((source / INDEX_NAME).open("rb") as index,
              gzip.open(target / f"{INDEX_NAME}.gz", "wb") as bundle):
            shutil.copyfileobj(index, bundle)

    public = destination / "public"
    public.mkdir()
    license_url = "https://raw.githubusercontent.com/vllm-project/vllm"
    license_url += f"/{_COMMIT}/LICENSE"
    with urlopen(license_url, timeout=15) as response:
        (public / "vllm-LICENSE.txt").write_bytes(response.read())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New deploy directory")
    stage_demo(parser.parse_args().destination)
