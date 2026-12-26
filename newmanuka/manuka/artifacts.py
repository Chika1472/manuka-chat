"""Publish complete preparation, checkpoint and ZIP files on local storage or Drive."""

from __future__ import annotations

import json
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

try:
    import orjson
except ImportError:
    orjson = None

read_line = orjson.loads if orjson is not None else json.loads


def write_line(stream, row: dict) -> None:
    """Write one UTF-8 JSON record to a binary stream."""
    if orjson is not None:
        stream.write(orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE))
    else:
        stream.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))


@contextmanager
def atomic_path(target: Path):
    """Keep the previous version available until its replacement is complete."""
    with NamedTemporaryFile(dir=target.parent, prefix=target.name + ".", suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path: Path, data: dict) -> None:
    with atomic_path(path) as tmp:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def copy_artifact(source: Path, directory: Path) -> None:
    with atomic_path(directory / source.name) as tmp:
        shutil.copyfile(source, tmp)


def archive_model(directory: Path, *, compress_weights: bool = False) -> Path:
    if not (directory / "model.pt").is_file():
        raise FileNotFoundError(directory / "model.pt")
    path = directory.with_name(directory.name + ".zip")
    with atomic_path(path) as tmp, ZipFile(tmp, "w") as archive:
        for file in sorted(directory.rglob("*")):
            if file.is_file() and file.suffix != ".tmp":
                # Deflating large floating-point tensors saves little space.
                compression = ZIP_STORED if file.suffix == ".pt" and not compress_weights else ZIP_DEFLATED
                archive.write(file, file.relative_to(directory.parent), compress_type=compression)
    return path
