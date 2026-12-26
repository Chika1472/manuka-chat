"""Measure complete optimizer updates on the same synthetic examples, with and without grouping.

Run from the repository root with python -m benchmarks.updates [0527|pretrain|sft].
Each pair uses the same seeded permutation. Timing includes collation, transfer, AMP,
forward, backward, gradient accumulation, clipping and AdamW. It excludes file I/O.
"""

from __future__ import annotations

import argparse
import gzip
import random
import statistics
import time
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from manuka.artifacts import write_line
from manuka.config import ARCHITECTURES, DEFAULTS
from manuka.corpus import IGNORE, SFT_KIND
from manuka.data import load_rows, make_loaders
from manuka.engine import Trainer
from manuka.model import GPTScratch

BATCH_SIZES = {"0527": 64, "pretrain": 4, "sft": 32}


def synthetic_rows(phase, vocab, count):
    rng = random.Random(42)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "rows.jsonl.gz"
        with gzip.open(path, "wb") as stream:
            for _ in range(count):
                if phase == "pretrain":
                    length = 512 if rng.random() < 0.33 else rng.randrange(16, 513)
                elif phase == "sft":
                    length = min(98, max(5, round(rng.lognormvariate(2.79, 0.60))))
                else:
                    length = min(138, max(5, round(rng.lognormvariate(2.56, 0.65))))
                ids = [1, *[rng.randrange(5, vocab) for _ in range(length - 2)], 3]
                row = {"kind": SFT_KIND if phase == "sft" else phase, "input_ids": ids}
                if phase != "pretrain":
                    start = max(3, min(length - 1, round(length * rng.uniform(0.3, 0.8))))
                    row["labels"] = [IGNORE] * start + ids[start:]
                write_line(stream, row)
        return load_rows(path, phase, max_len=512, vocab_size=vocab, pad_id=0)


def benchmark(phase):
    torch.manual_seed(42)
    arch = ARCHITECTURES["0527" if phase == "0527" else "pretrain"]
    size = BATCH_SIZES[phase]
    # Exactly two optimizer steps and a single held-out row.
    n = 2 * size * DEFAULTS[phase].accum + 1
    cfg = replace(DEFAULTS[phase], batch_size=size, val_fraction=1 / n, epochs=20)
    rows = synthetic_rows(phase, arch.vocab_size, n)
    loaders = {
        grouped: make_loaders(rows, replace(cfg, group_by_length=grouped), pin_memory=True)[0]
        for grouped in (False, True)
    }
    trainer = Trainer(GPTScratch(**asdict(arch)).cuda(), cfg, len(loaders[True]))
    times = {False: [], True: []}
    peaks = {False: [], True: []}
    print(f"{phase} | batch {size} x {cfg.accum} | {trainer.dtype}")
    for epoch in range(10):
        trainer.epoch = epoch
        for grouped in (False, True) if epoch % 2 == 0 else (True, False):
            loader = loaders[grouped]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            trainer.train_epoch(loader)
            torch.cuda.synchronize()
            if epoch >= 2:
                times[grouped].append((time.perf_counter() - start) * 1000 / len(loader))
                peaks[grouped].append(torch.cuda.max_memory_allocated() / 2**20)
    for grouped, loader in loaders.items():
        loader.sampler.generator.manual_seed(cfg.seed)
        inputs = sum(b.inputs.numel() for group in loader for b in group)
        print(
            f"  {'grouped ' if grouped else 'shuffled'} | {inputs:,} input positions in first epoch | "
            f"{statistics.median(times[grouped]):.2f} ms/update | {max(peaks[grouped]):.0f} MiB peak"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="?", choices=BATCH_SIZES)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("The benchmark requires CUDA")
    torch.set_float32_matmul_precision("high")
    print(torch.cuda.get_device_name(), torch.__version__)
    for recipe in (args.phase,) if args.phase else BATCH_SIZES:
        benchmark(recipe)
