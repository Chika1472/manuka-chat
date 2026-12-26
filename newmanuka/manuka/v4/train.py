"""Post-train a v3 retrieval adapter, calibrate on dev and publish a standalone v4."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import sentencepiece as spm
import torch
import torch.nn.functional as F

from ..artifacts import copy_artifact, save_json
from ..engine import save_torch
from ..v3.evaluate import accuracy, contrasts
from ..v3.prepare import DEFAULT_DATA, manifest_id, sha256
from .calibration import calibrate_memory
from .data import load_source
from .dialogues import DEFAULT_DIALOGUES, data_digest, load_dialogues
from .embeddings import extract_embeddings
from .memory import TokenMemory
from .model import AdapterConfig, ManukaV4
from .posttrain import PosttrainConfig, fit_adapter
from .ranking import calibrate, character_table, combine
from .response import fit_response
from .scoring import score_pairs
from .sft_data import response_intents, retrieval_rows

DEFAULT_BASE = Path("model/manuka-model-v3")
# Draw calibration distractors independently of the reporting seed (73).
DEV_SEED = 2026


def _dev_groups(rows, model, choices):
    return [
        list(contrasts(rows, model.sep, choices, DEV_SEED, model.max_len, vary_answers=answers))
        for answers in (True, False)
    ]


def _fit(model, train_vectors, dev_vectors, dev, groups, choices, config, seed):
    # contrasts() groups rows by category. Map by sequence rather than assuming
    # that the original row order or the number of distinct references is fixed.
    q_index, a_index = {}, {}
    for i, row in enumerate(dev):
        ids = row["input_ids"]
        cut = ids.index(model.sep) + 1
        q_index[tuple(ids[:cut])] = i
        a_index[tuple(ids[cut:])] = i
    device = model.roles.device
    q_ids, a_ids = torch.tensor(
        [(q_index[q], a_index[a]) for pairs in groups for q, a in pairs], device=device
    ).T
    best = None

    @torch.no_grad()
    def validate(epoch, entry):
        nonlocal best
        q = model.adapter(dev_vectors.questions)
        a = model.adapter(dev_vectors.answers)
        cosine = (q[q_ids] * a[a_ids]).sum(1).view(-1, choices)
        nll = -F.log_softmax(cosine * model.matching.scale, dim=1)[:, 0].mean().item()
        entry["dev_similarity_nll"] = nll
        if best is None or nll < best[0]:
            best = (
                nll,
                epoch,
                {k: v.detach().clone() for k, v in model.adapter.state_dict().items()},
            )
        print(json.dumps(entry), flush=True)

    initial = {"epoch": 0}
    validate(0, initial)
    history = fit_adapter(model.adapter, *train_vectors, config=config, seed=seed, on_epoch=validate)
    model.adapter.load_state_dict(best[2])
    return [initial, *history], best[1]


def _score_dev(model, memory, groups, specials, choices, batch_size):
    scored = [
        (
            score_pairs(model, pairs, specials, memory=memory, batch_size=batch_size),
            pairs,
        )
        for pairs in groups
    ]
    model.ranking = calibrate(*scored, choices=choices, character_table=model.character_table)
    report = {}
    for name, (scores, pairs) in zip(("answers", "prompts"), scored, strict=True):
        selected = combine(
            model.ranking,
            scores["forward"],
            scores["reverse"],
            scores["similarity"],
            pairs,
            character_table=model.character_table,
        )
        report[name] = {
            "default_weights": float(accuracy(scores["combined"], choices).mean()),
            "selected_weights": float(accuracy(selected, choices).mean()),
        }
    return report


def train(
    output: Path,
    *,
    base: Path = DEFAULT_BASE,
    data: Path = DEFAULT_DATA,
    device: str | None = None,
    epochs: int = 5,
    seed: int = 42,
    rank: int = 128,
    batch_size: int = 256,
    choices: int = 4,
    lr: float = 0.001,
    dialogues: Path | None = None,
    intent_layer: int | None = None,
    held_out: tuple[str, ...] = (),
):
    """Fit only on train. The frozen decoder lets us retain the exact v3 memory keys."""
    if output.resolve() in (base.resolve(), data.resolve()) or (
        output.exists() and (not output.is_dir() or any(output.iterdir()))
    ):
        raise FileExistsError(f"Choose a separate empty output directory: {output}")
    if choices < 2:
        raise ValueError("Calibration requires at least two choices")
    started = time.perf_counter()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg, rows, dev = load_source(base, data)
    if intent_layer is not None and (
        dialogues is None
        or type(intent_layer) is not int
        or not 1 <= intent_layer < cfg["matching"]["layer"]
    ):
        raise ValueError("Use --intent-layer between 1 and matching_layer - 1 with dialogue data")
    specials = cfg["special_tokens"]
    config = PosttrainConfig(
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        scale=cfg["matching"]["scale"],
        residual_weight=10.0,
    )
    adapter = AdapterConfig(rank=rank, dropout=0.4)
    base_hash = sha256(base / "model.pt")
    artifact = torch.load(base / "memory.pt", map_location="cpu", weights_only=True)
    if artifact["model_sha256"] != base_hash:
        raise ValueError("Memory and model weights do not match")
    if artifact["manifest_sha256"] != manifest_id(base):
        raise ValueError("Memory and training data do not match")
    memory = TokenMemory(**artifact["state"], **artifact["mixture"]).to(device).eval()
    if memory.center.numel() != cfg["d_model"] or memory.values.max() >= cfg["vocab_size"]:
        raise ValueError("Memory dimension or token IDs do not match the decoder")
    if device.type == "cpu":
        memory.float()

    torch.manual_seed(seed)
    model = ManukaV4.from_config({**cfg, "adapter": asdict(adapter)})
    # Make adapter initialization independent of how many frozen layers were built.
    torch.manual_seed(seed)
    model.adapter.down.reset_parameters()
    tokenizer = spm.SentencePieceProcessor(model_file=str(base / cfg["tokenizer_model"]))
    replay_count = len(rows)
    source_digest = None
    if dialogues is not None:
        source_digest = data_digest(dialogues)
        items = response_intents(
            load_dialogues(dialogues, tokenizer, model.max_len), tokenizer, specials, dev, held_out
        )
        if len(items) < 2:
            raise ValueError("At least two training intents must remain after excluding development data")
        rows.extend(retrieval_rows(items, specials))
    model.character_table = character_table(tokenizer)
    model.load_decoder(torch.load(base / "model.pt", map_location="cpu", weights_only=True))
    model.to(device).eval().requires_grad_(False)
    model.adapter.requires_grad_(True)
    groups = _dev_groups(dev, model, choices)
    print(
        f"Caching decoder embeddings on {device} | train {len(rows)} | dev {len(dev)}",
        flush=True,
    )
    training = extract_embeddings(model, rows, specials, batch_size=min(128, batch_size))
    validation = extract_embeddings(model, dev, specials, batch_size=min(128, batch_size))
    history, best_epoch = _fit(model, training, validation, dev, groups, choices, config, seed)
    del training, validation
    fit_seconds = time.perf_counter() - started

    batch = min(64, batch_size)
    calibration = calibrate_memory(model, memory, dev, specials, batch_size=batch)
    print(f"Dev token memory | {calibration}", flush=True)
    mixture = calibration["mixture"]
    memory.weight, memory.scale, memory.temperature = (
        mixture["weight"],
        mixture["scale"],
        mixture["temperature"],
    )
    ranking_metrics = _score_dev(model, memory, groups, specials, choices, batch)
    run = {
        "phase": "retrieval_posttraining",
        "base": base.name,
        "base_sha256": base_hash,
        "base_memory_sha256": sha256(base / "memory.pt"),
        "parameters": sum(p.numel() for p in model.parameters()),
        "training_pairs": {"replay": replay_count, "supplemental": len(rows) - replay_count},
        "dialogues_sha256": source_digest,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "settings": {**asdict(config), "seed": seed},
        "best_epoch": best_epoch,
        "history": history,
        "calibration": {
            "split": "dev",
            "choices": choices,
            "distractor_seed": DEV_SEED,
            "memory": calibration,
            "ranking": ranking_metrics,
        },
        "device": str(device),
        "seconds_through_fit": fit_seconds,
        "seconds_through_calibration": time.perf_counter() - started,
    }
    metadata = {
        **cfg,
        "model_type": model.model_type,
        "adapter": asdict(adapter),
        "ranking": asdict(model.ranking),
        "training": run,
    }

    # Publish config last, so the dashboard never selects a partial checkpoint.
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        staging = Path(tmp)
        copy_artifact(base / cfg["tokenizer_model"], staging)
        copy_artifact(base / "manifest.json", staging)
        save_torch(model.state_dict(), staging / "model.pt")
        artifact.update(model_sha256=sha256(staging / "model.pt"), mixture=mixture)
        save_torch(artifact, staging / "memory.pt")
        if dialogues is not None:
            metadata["dialogue"] = fit_response(
                model,
                tokenizer,
                dialogues,
                staging,
                intermediate_layer=intent_layer,
                held_out=held_out,
                dev=dev,
            )
            if metadata["dialogue"]["data_sha256"] != source_digest:
                raise ValueError("Dialogue data changed while fitting the retrieval adapter")
            print("Dialogue head |", metadata["dialogue"], flush=True)
        save_json(staging / "run.json", run)
        for file in staging.iterdir():
            file.replace(output / file.name)
        save_json(output / "config.json", metadata)
    print(
        f"{output} | epoch {best_epoch} | {model.ranking} | {ranking_metrics}",
        flush=True,
    )
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--choices", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument(
        "--intent-layer",
        type=int,
        help="Also pool prompt features at this earlier block",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dialogues", type=Path, default=DEFAULT_DIALOGUES)
    group.add_argument("--no-dialogues", dest="dialogues", action="store_const", const=None)
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
