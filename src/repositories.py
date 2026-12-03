"""Import local folders and public GitHub repositories as frozen snapshots."""

import errno
import hashlib
import os
import re
import signal
import stat
import subprocess
import tempfile
import time
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from pathspec import GitIgnoreSpec
from pydantic import BaseModel

from .index import build_index
from .models import MAX_CHUNK_SIZE, ImportStage
from .symbols import CODE_SUFFIXES

DEFAULT_WORKSPACE = "data/workspace"
_INDEX_VERSION = 1
SOURCE_SUFFIXES = CODE_SUFFIXES | {".md", ".txt"}
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_SOURCE_BYTES = 64 * 1024 * 1024
MAX_CLONE_BYTES = 512 * 1024 * 1024
MAX_FILES = 20_000
FETCH_TIMEOUT = 120
_IDENTIFIER = re.compile(r"[a-f0-9]{64}")
_GITHUB_PATH = re.compile(r"/([A-Za-z0-9-]+)/([A-Za-z0-9_.-]+)/?")
_EXCLUDED_DIRS = {".git", ".venv", "node_modules", "__pycache__"}


class Snapshot(BaseModel):
    """Metadata for a published source tree and its index."""

    id: str
    name: str
    source: str
    commit: str | None
    files: int
    chunks: int
    skipped: int


def github_url(source: str) -> str:
    """Canonicalize a public GitHub repository URL."""
    parts = urlsplit(source)
    match = _GITHUB_PATH.fullmatch(parts.path)
    if (parts.scheme != "https" or parts.netloc.lower() != "github.com"
            or parts.query or parts.fragment or not match):
        raise ValueError("Enter a public https://github.com/owner/repo URL")
    owner, repo = match.groups()
    repo = repo.removesuffix(".git")
    if repo in {"", ".", ".."}:
        raise ValueError("Enter a valid GitHub repository name")
    return f"https://github.com/{owner.lower()}/{repo.lower()}"


def _git_env() -> dict[str, str]:
    """Use public HTTPS without inherited Git configuration or prompts."""
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("GIT_")}
    env.update(
        GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
        GIT_TERMINAL_PROMPT="0", GIT_ALLOW_PROTOCOL="https",
        GIT_OPTIONAL_LOCKS="0",
    )
    return env


def _git(root: Path, *args: str, check: bool = True) -> bytes:
    """Read Git metadata without updating the repository."""
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, check=False,
            timeout=30, env=_git_env(),
        )
    except subprocess.TimeoutExpired as error:
        raise ValueError("Git metadata lookup timed out") from error
    if check and result.returncode:
        message = result.stderr.decode(errors="replace").strip()
        raise ValueError(message or "Git could not read the repository")
    return result.stdout


def _disk_bytes(root: Path) -> int:
    """Measure bytes in Git's temporary fetch directory."""
    total = 0
    for path in root.rglob("*"):
        with suppress(FileNotFoundError):
            entry = path.lstat()
            if stat.S_ISREG(entry.st_mode):
                total += entry.st_size
    return total


def _fetch(url: str, ref: str | None, checkout: Path) -> str:
    """Fetch one revision without checking out a worktree."""
    command = [
        "git", "-c", "http.followRedirects=false", "clone", "--quiet",
        "--no-checkout", "--depth=1", "--single-branch", "--no-tags",
    ]
    if ref is not None:
        if not ref or ref.startswith("-") or any(c.isspace() for c in ref):
            raise ValueError("Enter a valid branch or tag")
        command.append(f"--branch={ref}")
    command.extend(["--", url, str(checkout)])
    with tempfile.TemporaryFile() as errors, subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=errors, env=_git_env(), cwd=checkout.parent,
        start_new_session=os.name == "posix",
    ) as process:
        deadline = time.monotonic() + FETCH_TIMEOUT
        try:
            while process.poll() is None:
                if time.monotonic() >= deadline:
                    raise ValueError("GitHub fetch exceeded 120 seconds")
                if _disk_bytes(checkout) > MAX_CLONE_BYTES:
                    raise ValueError("GitHub download exceeds 512 MiB")
                time.sleep(0.2)
        finally:
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGKILL)
                    else:
                        process.kill()
        if process.returncode:
            errors.seek(0)
            detail = errors.read(2000).decode(errors="replace").strip()
            raise ValueError(f"GitHub import failed: {detail}")
        if _disk_bytes(checkout) > MAX_CLONE_BYTES:
            raise ValueError("GitHub download exceeds 512 MiB")
    return _git(checkout, "rev-parse", "HEAD").decode().strip()


def _candidate(path: str) -> bool:
    """Check whether a path names a supported regular source candidate."""
    relative = PurePosixPath(path)
    return (
        not relative.is_absolute() and ".." not in relative.parts
        and not _EXCLUDED_DIRS.intersection(relative.parts)
        and "\\" not in path
        and relative.suffix.lower() in SOURCE_SUFFIXES
    )


def _local_paths(root: Path, workspace: Path) -> Iterator[str]:
    """Enumerate live files, using Git ignore rules for working trees."""
    inside = _git(root, "rev-parse", "--is-inside-work-tree", check=False)
    if inside.strip() == b"true":
        entries = _git(
            root, "ls-files", "-z", "--cached", "--others",
            "--exclude-standard", "--deduplicate", "--", ".",
        )
        for entry in sorted(set(entries.rstrip(b"\x00").split(b"\x00"))):
            if entry:
                with suppress(UnicodeDecodeError):
                    yield entry.decode()
        return
    rules: dict[Path, GitIgnoreSpec] = {}
    for directory, subdirectories, filenames in os.walk(root):
        current = Path(directory)
        ignore_file = current / ".gitignore"
        if ignore_file.is_file() and not ignore_file.is_symlink():
            rules[current] = GitIgnoreSpec.from_lines(
                ignore_file.read_text(
                    encoding="utf-8", errors="replace",
                ).splitlines()
            )
        subdirectories[:] = sorted(
            name for name in subdirectories
            if name not in _EXCLUDED_DIRS
            and current / name != workspace
            and not _ignored(current / name, root, rules, directory=True)
        )
        for filename in sorted(filenames):
            path = current / filename
            if not _ignored(path, root, rules):
                yield path.relative_to(root).as_posix()


def _ignored(
    path: Path, root: Path, rules: dict[Path, GitIgnoreSpec],
    *, directory: bool = False,
) -> bool:
    """Apply scoped ignore rules in ordinary folders as Git would."""
    ignored = False
    for parent in reversed(path.parents):
        if parent not in rules or not parent.is_relative_to(root):
            continue
        relative = path.relative_to(parent).as_posix()
        if directory:
            relative += "/"
        result = rules[parent].check_file(relative)
        if result.include is not None:
            ignored = result.include
    return ignored


def _local_files(
    root: Path, workspace: Path,
) -> Iterator[tuple[str, bytes | None]]:
    """Read the live contents of each regular working-tree file."""
    for name in _local_paths(root, workspace):
        if not _candidate(name):
            continue
        path = root / name
        if path.is_relative_to(workspace) and workspace.is_relative_to(root):
            continue
        try:
            if not stat.S_ISREG(path.lstat().st_mode):
                continue
            if path.resolve() != path:
                continue
            with path.open("rb") as handle:
                content = handle.read(MAX_FILE_BYTES + 1)
        except FileNotFoundError:
            continue
        yield name, content if len(content) <= MAX_FILE_BYTES else None


def _remote_files(
    checkout: Path,
) -> Generator[tuple[str, bytes | None], None, None]:
    """Read supported regular blobs directly from the fetched Git tree."""
    entries = _git(checkout, "ls-tree", "-rz", "HEAD").split(b"\x00")
    size = subprocess.Popen(
        ["git", "-C", str(checkout), "cat-file", "--batch-command"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=_git_env(),
    )
    assert size.stdin is not None and size.stdout is not None
    try:
        with size.stdin as commands, size.stdout as result:
            for entry in entries:
                if not entry:
                    continue
                header, raw_path = entry.split(b"\t", 1)
                mode, kind, oid = header.split()
                if kind != b"blob" or mode not in {b"100644", b"100755"}:
                    continue
                try:
                    path = raw_path.decode()
                except UnicodeDecodeError:
                    continue
                if not _candidate(path):
                    continue
                commands.write(b"info " + oid + b"\n")
                commands.flush()
                fields = result.readline().split()
                if len(fields) != 3:
                    raise ValueError("Git could not read a source blob")
                length = int(fields[2])
                if length > MAX_FILE_BYTES:
                    yield path, None
                    continue
                commands.write(b"contents " + oid + b"\n")
                commands.flush()
                if result.readline().split() != fields:
                    raise ValueError("Git returned inconsistent blob metadata")
                data = result.read(length)
                if len(data) != length or result.read(1) != b"\n":
                    raise ValueError("Git returned a truncated source blob")
                yield path, data
    finally:
        try:
            size.wait(timeout=30)
        except subprocess.TimeoutExpired as error:
            size.kill()
            size.wait()
            raise ValueError("Git blob reader did not stop") from error


@contextmanager
def _input_files(
    source: str, ref: str | None, temporary: Path,
) -> Iterator[tuple[str, str, str | None, Iterator[tuple[str, bytes | None]]]]:
    """Resolve input and manage the lifetime of its file iterator."""
    if "://" in source:
        url = github_url(source)
        checkout = temporary / "git"
        commit = _fetch(url, ref, checkout)
        name = url.removeprefix("https://github.com/")
        files = _remote_files(checkout)
        try:
            yield name, url, commit, files
        finally:
            files.close()
    else:
        if ref is not None:
            raise ValueError("Use --ref with a GitHub URL")
        root = Path(source).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"Local folder does not exist: {root}")
        workspace = temporary.parent
        if root == workspace:
            raise ValueError("Choose a folder outside the workspace root")
        yield (
            root.name or str(root), str(root), None,
            _local_files(root, workspace),
        )


class RepositoryStore:
    """Keep ready snapshots and expose consistent paths to index readers."""

    def __init__(self, root: Path) -> None:
        """Resolve the directory shared by CLI and web."""
        self.root = root.expanduser().resolve()
        self.snapshots = self.root / "snapshots"

    def directory(self, snapshot_id: str) -> Path:
        """Resolve an opaque snapshot ID inside the workspace."""
        if not _IDENTIFIER.fullmatch(snapshot_id):
            raise KeyError("Snapshot not found")
        path = self.snapshots / snapshot_id
        if not path.is_dir():
            raise KeyError("Snapshot not found")
        return path

    def get(self, snapshot_id: str) -> Snapshot:
        """Load a published snapshot's metadata."""
        path = self.directory(snapshot_id) / "metadata.json"
        try:
            return Snapshot.model_validate_json(path.read_bytes())
        except FileNotFoundError as error:
            raise KeyError("Snapshot not found") from error

    def list(self) -> list[Snapshot]:
        """List published snapshots newest first."""
        if not self.snapshots.is_dir():
            return []
        snapshots = []
        for path in self.snapshots.iterdir():
            if _IDENTIFIER.fullmatch(path.name):
                with suppress(FileNotFoundError, KeyError):
                    timestamp = (path / "metadata.json").stat().st_mtime_ns
                    snapshots.append((timestamp, self.get(path.name)))
        snapshots.sort(key=lambda entry: entry[0], reverse=True)
        return [snapshot for _, snapshot in snapshots]

    def delete(self, snapshot_id: str) -> None:
        """Unpublish a snapshot before removing its managed files."""
        path = self.directory(snapshot_id)
        if path.is_symlink() or self.snapshots.is_symlink():
            raise KeyError("Snapshot not found")
        with tempfile.TemporaryDirectory(
            dir=self.root, prefix=".deleted-",
        ) as temporary:
            try:
                path.rename(Path(temporary) / "snapshot")
            except FileNotFoundError as error:
                raise KeyError("Snapshot not found") from error

    def import_source(
        self, source: str, ref: str | None = None,
        progress: Callable[[str], None] = lambda _: None,
    ) -> Snapshot:
        """Copy and index an input before atomically publishing it."""
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.snapshots.mkdir(mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.root) as staging:
            temporary = Path(staging)
            publish = temporary / "snapshot"
            corpus = publish / "source"
            corpus.mkdir(parents=True)
            progress(ImportStage.READING)
            with _input_files(source, ref, temporary) as entry:
                name, origin, commit, files = entry
                digest = hashlib.sha256()
                version = f"{_INDEX_VERSION}\x00{origin}\x00{commit or ''}\x00"
                digest.update(version.encode())
                total = count = skipped = 0
                for path, text in files:
                    if text is None or b"\x00" in text:
                        skipped += 1
                        continue
                    try:
                        text.decode()
                    except UnicodeDecodeError:
                        skipped += 1
                        continue
                    total += len(text)
                    count += 1
                    if total > MAX_SOURCE_BYTES or count > MAX_FILES:
                        raise ValueError("Source exceeds import limits")
                    destination = corpus / path
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(text)
                    digest.update(path.encode() + b"\x00")
                    digest.update(hashlib.sha256(text).digest())

            snapshot_id = digest.hexdigest()
            if not count:
                raise ValueError("No supported UTF-8 source files found")
            try:
                return self.get(snapshot_id)
            except KeyError:
                pass
            progress(ImportStage.INDEXING)
            chunks = build_index(corpus, publish, MAX_CHUNK_SIZE, managed=True)
            progress(ImportStage.SAVING)
            snapshot = Snapshot(
                id=snapshot_id, name=name, source=origin, commit=commit,
                files=count, chunks=chunks, skipped=skipped,
            )
            (publish / "metadata.json").write_text(
                snapshot.model_dump_json(), encoding="utf-8",
            )
            try:
                publish.rename(self.snapshots / snapshot_id)
            except OSError as error:
                if error.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                    raise
            return self.get(snapshot_id)
