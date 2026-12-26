"""Pack v5 sources and dialogue data, optionally adding a v4 base and train/dev replay.

Unpack in an empty directory. With both --base and --data, the training inputs
land in model/manuka-model-v4 and text_dataset/manuka-v3/prepared. The v4 copy
is for training. The package excludes token memory and response
artifacts, as well as raw data, test splits, other checkpoints and run logs.

Run these commands from the extracted directory with Python 3.11 or later.
  python -m pip install -r requirements.txt
  python -m benchmarks.v5_speed --device cpu --warmup 1 --iterations 2

With a bundled v4 checkpoint and replay, try one update per stage.
  python -m manuka.v5.train run --pilot-steps 1 --preferences data/v5
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from ..artifacts import atomic_path
from ..v3.prepare import DEFAULT_DATA, checked_split, manifest_id, sha256

ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = Path("model/manuka-model-v4")
_TOPICS = (
    "breakups",
    "chat",
    "feelings",
    "food",
    "friends",
    "home",
    "outdoors",
    "romance",
    "routine",
    "study",
    "work",
)
_SOURCES = (
    "README.md",
    "requirements.txt",
    "manuka/*.py",
    "manuka/v3/*.py",
    "manuka/v4/*.py",
    "manuka/v5/*.py",
    "manuka/v5/train.py",
    "manuka/v5/exclusion.py",
    "streamlit-dashboard/*.py",
    "tests/test*.py",
    "benchmarks/v*.py",
    "benchmarks/v5_sensitivity.py",
    "benchmarks/v4_dialogue_eval.jsonl",
    # Name each evaluation input. Never sweep local judgments or probe outputs
    # into an archive, even when their filenames start with the same prefix.
    "benchmarks/v5_controls.jsonl",
    "benchmarks/v5_dialogue_eval.jsonl",
    "benchmarks/v5_sensitivity.jsonl",
    "benchmarks/v5_smoke.jsonl",
    *(f"data/{version}/{topic}.jsonl" for version in ("v4", "v4-extended") for topic in _TOPICS),
    "data/v4/README.md",
    *(f"data/v5/{topic}.jsonl" for topic in ("boundaries", "context", "practical", "support")),
    "data/v5/README.md",
    "data/v5-contrast/events.jsonl",
    "data/v5-contrast/tasks.jsonl",
    "docs/v5/*.md",
)


def _file(root: Path, name: str) -> Path:
    """Only allow regular files at their stated location (including on Windows)."""
    source = root / name
    if not re.fullmatch(r"[\w.-]+", source.name) or source.name.startswith("."):
        raise ValueError(f"Unsafe filename: {name!r}")
    if not source.is_relative_to(root) or source.resolve(strict=True) != source:
        raise ValueError(f"Expected an unlinked file under {root}: {name}")
    if not source.is_file():
        raise ValueError(f"Expected a regular file: {source}")
    return source


def _training_files(base: Path, data: Path) -> dict[Path, Path]:
    base, data = base.resolve(strict=True), data.resolve(strict=True)
    cfg_file = _file(base, "config.json")
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    if (
        not isinstance(cfg, dict)
        or cfg.get("model_type") != "manuka_v4"
        or "loop" in cfg
        or not isinstance(cfg.get("training", {}), dict)
    ):
        raise ValueError("The training bundle requires a manuka_v4 checkpoint")
    name = cfg.get("tokenizer_model")
    if not isinstance(name, str) or not re.fullmatch(r"[\w-][\w.-]*\.model", name):
        raise ValueError("Expected a local tokenizer .model filename")
    tokenizer = _file(base, name)
    weights = _file(base, "model.pt")
    with weights.open("rb") as stream:
        header = stream.read(64)
    if not header or header.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise ValueError("Expected actual v4 model weights, not an empty file or Git LFS pointer")
    training = cfg.get("training", {})
    if "model_sha256" in training and training["model_sha256"] != sha256(weights):
        raise ValueError("The model weights differ from the v4 configuration")
    files = {
        BASE_DIR / "config.json": cfg_file,
        BASE_DIR / "model.pt": weights,
        BASE_DIR / "manifest.json": _file(base, "manifest.json"),
        BASE_DIR / name: tokenizer,
        DEFAULT_DATA / "manifest.json": _file(data, "manifest.json"),
    }
    if manifest_id(base) != manifest_id(data):
        raise ValueError("The replay manifest differs from the v4 checkpoint")
    for split in ("train", "dev"):
        path = _file(data, f"{split}.jsonl.gz")
        checked_split(data, split, cfg, tokenizer)
        files[DEFAULT_DATA / path.name] = path
    return files


def bundle(output: Path, *, base: Path | None = None, data: Path | None = None) -> Path:
    """Write a deterministic ZIP and a sha256sum-compatible sidecar, without replacing files."""
    if (base is None) != (data is None):
        raise ValueError("Pass --base and --data together or omit both")
    if output.suffix != ".zip" or any(c in output.name for c in "\r\n\\"):
        raise ValueError("Expected a .zip filename")
    checksum = output.with_suffix(".zip.sha256")
    for target in (output, checksum):
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
    files = _training_files(base, data) if base is not None and data is not None else {}
    for pattern in _SOURCES:
        matches = list(ROOT.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"Missing bundle input: {pattern}")
        for source in matches:
            name = source.relative_to(ROOT)
            files[name] = _file(ROOT, name.as_posix())
    output.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(checksum) as digest, atomic_path(output) as tmp:
        with ZipFile(tmp, "w") as archive:
            for name, source in sorted(files.items(), key=lambda pair: pair[0].as_posix()):
                # Fixed timestamps, modes and ordering make the same checkout reproducible.
                info = ZipInfo(name.as_posix())
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                info.file_size = source.stat().st_size
                info.compress_type = ZIP_STORED if source.suffix in {".pt", ".gz"} else ZIP_DEFLATED
                with source.open("rb") as reader, archive.open(info, "w") as writer:
                    shutil.copyfileobj(reader, writer, length=1024 * 1024)
        digest.write_text(f"{sha256(tmp)}  {output.name}\n", encoding="utf-8", newline="\n")
    return output


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("output", type=Path, help="A new local .zip path")
    parser.add_argument("--base", type=Path, help="v4 checkpoint directory (requires --data)")
    parser.add_argument("--data", type=Path, help="Prepared v3 replay directory (requires --base)")
    path = bundle(**vars(parser.parse_args()))
    print(path.with_suffix(".zip.sha256").read_text(encoding="utf-8").rstrip())


if __name__ == "__main__":
    main()
