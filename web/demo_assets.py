"""Prepare the demo workspace and fetch pinned public Qwen weights."""

import gzip
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj, copytree
from tempfile import TemporaryDirectory, gettempdir
from urllib.request import urlopen

_QWEN_WEIGHTS = "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF"
_QWEN_REVISION = "50968a4468ef4233ed78cd7c3de230dd1d61a56b"
_QWEN_SHA256 = (
    "0ed6dab036349ba8198324c70002a15397e8bdeb06748eee5c631f872e1eaf2f"
)


def unpack_workspace(bundle: Path, workspace: Path) -> None:
    """Expand the bundled SQLite index into writable temporary storage."""
    from src.index import INDEX_NAME

    for snapshot in (bundle / "snapshots").iterdir():
        target = workspace / "snapshots" / snapshot.name
        copytree(snapshot, target, ignore=lambda *_: [f"{INDEX_NAME}.gz"])
        with (gzip.open(snapshot / f"{INDEX_NAME}.gz", "rb") as index,
              (target / INDEX_NAME).open("wb") as output):
            copyfileobj(index, output)


def download(url: str, destination: Path, checksum: str | None = None) -> None:
    """Download a build asset and verify its checksum when supplied."""
    with urlopen(url, timeout=25) as source, destination.open("wb") as target:
        copyfileobj(source, target)
    if checksum is not None:
        with destination.open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != checksum:
                raise ValueError(f"Checksum mismatch for {destination.name}")


def model_weights() -> Path:
    """Reuse verified weights for the life of a warm function instance."""
    cache = Path(gettempdir()) / "raglens-qwen"
    cache.mkdir(exist_ok=True)
    filename = "Qwen3-0.6B-UD-IQ3_XXS.gguf"
    path = cache / filename
    if not path.is_file():
        with TemporaryDirectory(dir=cache) as directory:
            pending = Path(directory) / filename
            download(
                f"{_QWEN_WEIGHTS}/resolve/{_QWEN_REVISION}/{filename}",
                pending,
                _QWEN_SHA256,
            )
            pending.replace(path)
    return path
