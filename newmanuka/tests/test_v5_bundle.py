"""Build local transfer packages with dummy byte strings instead of model weights."""

import json
from zipfile import ZIP_STORED, ZipFile

import pytest

from manuka.artifacts import save_json
from manuka.v3.prepare import sha256
from manuka.v5 import bundle

_DIAGNOSTICS = {
    "manuka/v5/branch.py",
    "manuka/v5/centered.py",
    "manuka/v5/reading.py",
    "benchmarks/v5_decompose.py",
    "benchmarks/v5_factorial.py",
    "benchmarks/v5_gradient.py",
    "benchmarks/v5_patch.py",
    "benchmarks/v5_reader_probe.py",
    "benchmarks/v5_sampling_probe.py",
    "benchmarks/v5_token_probe.py",
    "benchmarks/v5_trace.py",
}


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "source"
    sources = {p.replace("*", "tiny") for p in bundle._SOURCES} | _DIAGNOSTICS
    for name in sources | {
        ".env",
        "manuka/__pycache__/tiny.pyc",
        "private/extra.py",
        "data/v5/log.txt",
        "benchmarks/answers.jsonl",
        "data/v4-personal/extra.jsonl",
        "dist/last.pt",
        "data/v5/private.jsonl",
        "data/v4/my_chats.jsonl",
        "data/v5-contrast/notes.jsonl",
        "benchmarks/v5_controls_draft.jsonl",
        "benchmarks/v5_trace.json",
        "benchmarks/v5_patch.pt",
        "benchmarks/private/key.jsonl",
        "benchmarks/judge/blind.jsonl",
        "model/manuka-model-v4/model.pt",
        "text_dataset/manuka-v3/prepared/test.jsonl.gz",
    }:
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(name.encode())
    monkeypatch.setattr(bundle, "ROOT", root.resolve())
    return root, sources


@pytest.fixture
def inputs(tmp_path):
    base, data = tmp_path / "my-base", tmp_path / "prepared"
    base.mkdir()
    data.mkdir()
    for name in ("model.pt", "spm.model", "dialogue.pt", "memory.pt", "last.pt", "run.json"):
        (base / name).write_bytes(name.encode())
    cfg = {"model_type": "manuka_v4", "tokenizer_model": "spm.model", "max_len": 32}
    save_json(base / "config.json", cfg)
    manifest = {"max_len": 32, "tokenizer_sha256": sha256(base / "spm.model"), "splits": {}}
    for name in ("train", "dev", "test"):
        path = data / f"{name}.jsonl.gz"
        path.write_bytes(name.encode())
        manifest["splits"][name] = {"file_sha256": sha256(path)}
    save_json(base / "manifest.json", manifest)
    (data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return base, data


def test_code_archive_is_reproducible_and_selective(project, tmp_path):
    root, sources = project
    path = bundle.bundle(tmp_path / "dist" / "code.zip")
    with ZipFile(path) as z:
        assert z.namelist() == sorted(sources)
        assert {
            "manuka/v5/train.py",
            "manuka/v5/exclusion.py",
            "benchmarks/v5_sensitivity.py",
            "data/v5-contrast/events.jsonl",
            "data/v5-contrast/tasks.jsonl",
        } <= set(z.namelist())
        assert {n for n in z.namelist() if n.startswith("benchmarks/") and n.endswith(".jsonl")} == {
            "benchmarks/v4_dialogue_eval.jsonl",
            "benchmarks/v5_dialogue_eval.jsonl",
            "benchmarks/v5_controls.jsonl",
            "benchmarks/v5_sensitivity.jsonl",
            "benchmarks/v5_smoke.jsonl",
        }
        for name in sources:
            assert z.read(name) == (root / name).read_bytes()
    assert path.with_suffix(".zip.sha256").read_bytes() == f"{sha256(path)}  code.zip\n".encode()
    assert sha256(bundle.bundle(tmp_path / "second.zip")) == sha256(path)
    with pytest.raises(FileExistsError):
        bundle.bundle(path)


def test_training_inputs_are_portable_and_exclude_test_and_memory(project, inputs, tmp_path):
    _, sources = project
    base, data = inputs
    path = bundle.bundle(tmp_path / "full.zip", base=base, data=data)
    model_dir = "model/manuka-model-v4"
    prepared = "text_dataset/manuka-v3/prepared"
    expected = (
        sources
        | {f"{model_dir}/{name}" for name in ("model.pt", "spm.model", "config.json", "manifest.json")}
        | {f"{prepared}/{name}" for name in ("manifest.json", "train.jsonl.gz", "dev.jsonl.gz")}
    )
    with ZipFile(path) as z:
        assert z.namelist() == sorted(expected)
        assert z.getinfo(f"{model_dir}/model.pt").compress_type == ZIP_STORED
        assert z.read(f"{model_dir}/config.json") == (base / "config.json").read_bytes()
        assert z.read(f"{prepared}/dev.jsonl.gz") == b"dev"


@pytest.mark.parametrize("name", ["../private.model", r"..\private.model", "C:token.model", "memory.pt"])
def test_reject_nonlocal_or_mislabeled_tokenizer(inputs, tmp_path, name):
    base, data = inputs
    save_json(base / "config.json", {"model_type": "manuka_v4", "tokenizer_model": name})
    with pytest.raises(ValueError, match="tokenizer"):
        bundle.bundle(tmp_path / "bad.zip", base=base, data=data)


@pytest.mark.parametrize("name", ["manifest.json", "train.jsonl.gz", "dev.jsonl.gz", "spm.model"])
def test_corrupt_input_leaves_no_output(inputs, tmp_path, name):
    base, data = inputs
    directory = base if name == "spm.model" else data
    (directory / name).write_bytes(b"{}")
    with pytest.raises(ValueError, match="manifest|Tokenizer"):
        bundle.bundle(tmp_path / "bad.zip", base=base, data=data)
    assert not list(tmp_path.glob("bad.zip*"))


@pytest.mark.parametrize("contents", [b"", b"version https://git-lfs.github.com/spec/v1\n"])
def test_reject_missing_weight_payload(inputs, tmp_path, contents):
    base, data = inputs
    (base / "model.pt").write_bytes(contents)
    with pytest.raises(ValueError, match="model weights"):
        bundle.bundle(tmp_path / "pointer.zip", base=base, data=data)


def test_weight_digest_is_checked_when_available(inputs, tmp_path):
    base, data = inputs
    cfg = base / "config.json"
    meta = json.loads(cfg.read_text(encoding="utf-8"))
    save_json(cfg, {**meta, "training": {"model_sha256": "0" * 64}})
    with pytest.raises(ValueError, match="model weights"):
        bundle.bundle(tmp_path / "invalid.zip", base=base, data=data)


@pytest.mark.parametrize(
    "required",
    [
        "manuka/v5/train.py",
        "manuka/v5/exclusion.py",
        "benchmarks/v5_controls.jsonl",
        "benchmarks/v5_smoke.jsonl",
        "benchmarks/v5_sensitivity.py",
    ],
)
def test_reject_missing_entry_point_or_input(project, tmp_path, required):
    root, _ = project
    (root / required).unlink()
    with pytest.raises(FileNotFoundError, match=required):
        bundle.bundle(tmp_path / "missing.zip")
    assert not list(tmp_path.glob("missing.zip*"))


def test_require_paired_arguments_and_preserve_existing_checksum(tmp_path):
    output = tmp_path / "train.zip"
    with pytest.raises(ValueError, match="together"):
        bundle.bundle(output, base=tmp_path)
    with pytest.raises(ValueError, match="together"):
        bundle.bundle(output, data=tmp_path)
    checksum = output.with_suffix(".zip.sha256")
    checksum.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        bundle.bundle(output)
    assert not output.exists() and checksum.read_bytes() == b"keep"


def test_archive_write_failure_rolls_back(project, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("no space")

    monkeypatch.setattr(bundle.shutil, "copyfileobj", fail)
    with pytest.raises(OSError, match="no space"):
        bundle.bundle(tmp_path / "bad.zip")
    assert not list(tmp_path.glob("bad.zip*"))
