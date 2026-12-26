"""Train the decoder, rebuild its memory and fit the v4 retrieval heads.

Start from model/manuka-model-v3 or the model/ directory produced by
python -m manuka.v4.pretrain. Both use the original v3 prepared train and dev
splits and data/v4-extended. The selected standalone v4 is written to model/
under the run directory. Repeat the same command with --resume to continue.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader

from ..artifacts import copy_artifact, save_json
from ..config import TrainConfig
from ..data import load_rows
from ..engine import Trainer, save_torch
from ..v3.prepare import DEFAULT_DATA, checked_split, manifest_id, sha256
from .batching import make_sft_loaders
from .dialogues import data_digest
from .memory import build_memory
from .model import training_decoder
from .sft_data import prepare_sft
from .sft_objective import SFTObjective
from .train import DEFAULT_BASE, train

DEFAULT_DIALOGUES = Path("data/v4-extended")


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _run_decoder(
    output: Path,
    base: Path,
    cfg: dict,
    settings: TrainConfig,
    device,
    resume: bool,
    max_drift: float,
    objective: SFTObjective,
    prompt_rank: int,
    prompt_lr: float,
):
    def split(name):
        return load_rows(
            output / "prepared" / f"{name}.jsonl.gz",
            "sft",
            max_len=cfg["max_len"],
            vocab_size=cfg["vocab_size"],
            pad_id=cfg["special_tokens"]["PAD"],
        )

    training, dev = make_sft_loaders(
        split("train"),
        split("dev"),
        settings,
        pin_memory=device.type == "cuda",
        reverse_weight=objective.reverse_weight,
    )
    held = split("style_dev")
    style = DataLoader(
        range(len(held)),
        batch_size=settings.batch_size,
        collate_fn=held.batch,
        generator=torch.Generator(),
    )
    random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    net = training_decoder(
        base,
        cfg,
        gradient_checkpointing=settings.gradient_checkpointing,
        prompt_rank=prompt_rank,
    ).to(device)
    groups = None
    if prompt_rank:
        # Give the new zero-output branch its own LR while keeping the v3 stack conservative.
        shared = [
            p
            for k, p in net.named_parameters()
            if p.requires_grad and not k.startswith("prompt_attention.")
        ]
        groups = [
            {"params": shared},
            {"params": net.prompt_attention.parameters(), "lr": prompt_lr},
        ]
    trainer = Trainer(net, settings, len(training), parameter_groups=groups, loss_fn=objective)
    last, log = output / "last.pt", output / "history.json"

    def evaluate():
        original = trainer.evaluate(dev)
        supplemental = trainer.evaluate(style)
        score = (original + supplemental) / 2
        if not math.isfinite(score):
            raise FloatingPointError("Non-finite SFT evaluation")
        eligible = not history or original <= history[0]["dev_nll"] + max_drift
        if eligible and score < trainer.best:
            trainer.best, trainer.bad_epochs = score, 0
            # Write the improved weights first. Retain the old best until last.pt commits.
            if trainer.epoch:
                save_torch(net.state_dict(), output / f"best-{trainer.epoch}.pt")
        else:
            trainer.bad_epochs += 1
        entry = dict(
            epoch=trainer.epoch,
            dev_nll=original,
            style_nll=supplemental,
            score=score,
            eligible=eligible,
        )
        if trainer.epoch and trainer.bad_epochs == 0:
            entry["sha256"] = sha256(output / f"best-{trainer.epoch}.pt")
        history.append(entry)
        print(json.dumps(entry), flush=True)
        save_json(log, history)
        trainer.save_checkpoint(last)

    if resume and last.exists():
        trainer.resume(last)
        history = _read(log)[: trainer.epoch + 1]
        if [x["epoch"] for x in history] != list(range(trainer.epoch + 1)) or min(
            x["score"] for x in history if x["eligible"]
        ) != trainer.best:
            raise ValueError("The SFT history and optimizer checkpoint do not match")
    else:
        history = []
        evaluate()  # A bad run must not replace the initial decoder.
    while trainer.epoch < settings.epochs and trainer.bad_epochs < settings.patience:
        trainer.train_epoch(training)
        trainer.epoch += 1
        evaluate()
    return min((x for x in history if x["eligible"]), key=lambda x: x["score"])


def finetune(
    output: Path,
    *,
    base: Path = DEFAULT_BASE,
    data: Path = DEFAULT_DATA,
    dialogues: Path = DEFAULT_DIALOGUES,
    device: str | None = None,
    epochs: int = 3,
    batch_size: int = 32,
    accum: int = 2,
    lr: float = 5e-6,
    seed: int = 42,
    gradient_checkpointing: bool = False,
    resume: bool = False,
    adapter_epochs: int = 5,
    loss_chunk_size: int = 1024,
    max_dev_drift: float = 0.02,
    intent_layer: int | None = None,
    reverse_weight: float = 0.2,
    prompt_rank: int | None = None,
    prompt_lr: float = 2e-4,
) -> Path:
    """Run SFT from the released v3 or a compatible continued-pretraining checkpoint."""
    if not resume and output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Choose an empty run directory or use --resume: {output}")
    if adapter_epochs < 1 or not math.isfinite(lr):
        raise ValueError("Expected positive adapter_epochs and finite learning rate")
    if not math.isfinite(max_dev_drift) or max_dev_drift < 0:
        raise ValueError("Maximum dev drift must be finite and nonnegative")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    objective = SFTObjective(reverse_weight=reverse_weight)
    settings = TrainConfig(
        batch_size=batch_size,
        accum=accum,
        epochs=epochs,
        seed=seed,
        base_lr=lr,
        min_lr=0.1 * lr,
        weight_decay=0.02,
        label_smoothing=0,
        gradient_checkpointing=gradient_checkpointing,
        loss_chunk_size=loss_chunk_size,
        patience=2,
    )
    cfg = _read(base / "config.json")
    if cfg.get("model_type") != "manuka_v3" or manifest_id(base) != manifest_id(data):
        raise ValueError("Expected a v3 decoder and matching replay data")
    if prompt_rank is None:
        prompt_rank = min(64, cfg["d_model"])
    if type(prompt_rank) is not int or not 0 <= prompt_rank <= cfg["d_model"]:
        raise ValueError("Prompt rank must be an integer between zero and the decoder width")
    if not math.isfinite(prompt_lr) or prompt_lr <= 0:
        raise ValueError("Prompt learning rate must be finite and positive")
    if intent_layer is not None and (
        type(intent_layer) is not int or not 1 <= intent_layer < cfg["matching"]["layer"]
    ):
        raise ValueError("Use an intermediate intent layer before the matching block")
    for name in ("train", "dev"):
        checked_split(data, name, cfg, base / cfg["tokenizer_model"])
    inputs = {
        "base_sha256": sha256(base / "model.pt"),
        "config_sha256": sha256(base / "config.json"),
        "replay_manifest": manifest_id(data),
        "dialogues_sha256": data_digest(dialogues),
        "settings": asdict(settings),
        "adapter_epochs": adapter_epochs,
        "max_dev_drift": max_dev_drift,
        "intent_layer": intent_layer,
        "reverse_weight": reverse_weight,
        "prompt_rank": prompt_rank,
        "prompt_lr": prompt_lr,
    }
    previous = cfg.get("training", {})
    if previous.get("phase") == "continued_pretrain" and (
        previous.get("model_sha256") != inputs["base_sha256"]
        or previous.get("manifest_sha256") != inputs["replay_manifest"]
    ):
        raise ValueError("The pretraining export does not match the selected decoder or replay manifest")
    prepared, final = output / "prepared", output / "model"
    plan_path = output / "plan.json"
    if resume:
        plan = _read(plan_path)
        if inputs != plan["inputs"]:
            raise ValueError(
                "Resume requires unchanged base weights, data, tokenizer and training settings"
            )
        for name, info in plan["prepared"]["splits"].items():
            if sha256(prepared / f"{name}.jsonl.gz") != info["file_sha256"]:
                raise ValueError(f"Modified SFT split: {name}")
        if final.exists():
            expected = _read(output / "export.json")
            required = {
                "model.pt",
                "memory.pt",
                "dialogue.pt",
                "config.json",
                cfg["tokenizer_model"],
                "manifest.json",
                "run.json",
            }
            if not required <= expected.keys() or any(
                not (final / name).is_file() or sha256(final / name) != expected[name] for name in required
            ):
                raise ValueError("A completed SFT export was modified or is incomplete")
            exported = _read(final / "config.json")
            if exported.get("model_type") != "manuka_v4" or exported.get("sft", {}).get("inputs") != inputs:
                raise ValueError("Unexpected existing export")
            return final
    else:
        output.mkdir(parents=True, exist_ok=True)
        plan = {
            "inputs": inputs,
            "prepared": prepare_sft(base, data, dialogues, prepared, seed=seed),
        }
        save_json(plan_path, plan)
    if plan["prepared"]["dialogues_sha256"] != inputs["dialogues_sha256"]:
        raise ValueError("Dialogue data changed during preparation")
    if plan["prepared"]["response_intents"] < 2:
        raise ValueError("At least two training intents must remain after excluding development data")
    best = _run_decoder(
        output,
        base,
        cfg,
        settings,
        device,
        resume,
        max_dev_drift,
        objective,
        prompt_rank,
        prompt_lr,
    )
    selected = output / f"best-{best['epoch']}.pt" if best["epoch"] else base / "model.pt"
    if not selected.is_file() or sha256(selected) != best.get("sha256", inputs["base_sha256"]):
        raise ValueError("The selected decoder is missing or has changed")
    sft = {
        "inputs": inputs,
        "selected": best,
        "source_phase": cfg.get("training", {}).get("phase"),
    }
    # Token-memory keys depend on the exact decoder. Rebuild even if the source
    # has its own memory. A temporary export is never picked up by the dashboard.
    with TemporaryDirectory(dir=output) as temp:
        tuned = Path(temp) / "decoder"
        tuned.mkdir()
        for source in (base / cfg["tokenizer_model"], base / "manifest.json"):
            copy_artifact(source, tuned)
        decoder_cfg = {
            **cfg,
            "model_type": "manuka_v4_decoder",
            "prompt_rank": prompt_rank if best["epoch"] else 0,
            "training": {"phase": "sft", **sft},
            "sft": sft,
        }
        save_json(tuned / "config.json", decoder_cfg)
        shutil.copyfile(selected, tuned / "model.pt")
        build_memory(tuned, data, device=str(device), seed=seed)
        stage = Path(temp) / "export"
        train(
            stage,
            base=tuned,
            data=data,
            dialogues=dialogues,
            device=str(device),
            epochs=adapter_epochs,
            seed=seed,
            intent_layer=intent_layer,
            held_out=tuple(plan["prepared"]["style_dev_names"]),
        )
        if _read(stage / "config.json")["dialogue"]["data_sha256"] != inputs["dialogues_sha256"]:
            raise ValueError("Dialogue data changed between SFT and fitting the response head")
        save_json(output / "export.json", {p.name: sha256(p) for p in sorted(stage.iterdir())})
        stage.rename(final)
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Run directory. The export goes under model/.")
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--dialogues", type=Path, default=DEFAULT_DIALOGUES)
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--adapter-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument(
        "--prompt-rank",
        type=int,
        help="Prompt attention width (default up to 64). Use 0 to disable.",
    )
    parser.add_argument(
        "--prompt-lr",
        type=float,
        default=2e-4,
        help="New prompt attention learning rate",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss-chunk-size", type=int, default=1024)
    parser.add_argument(
        "--max-dev-drift",
        type=float,
        default=0.02,
        help="Allowed replay NLL increase in nats/token",
    )
    parser.add_argument(
        "--reverse-weight",
        type=float,
        default=0.2,
        help="Set to zero for forward-only SFT",
    )
    parser.add_argument(
        "--intent-layer",
        type=int,
        help="Also read this earlier layer when fitting the intent kernel",
    )
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--resume", action="store_true")
    print(finetune(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
