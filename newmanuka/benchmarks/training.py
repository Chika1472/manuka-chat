"""Compare the original padded loss and current training loss on fixed synthetic batches.

Run from the repository root with python -m benchmarks.training on a CUDA machine.
Measures forward + backward only. Neither optimizer nor input pipeline is timed.
"""

from __future__ import annotations

import statistics
from dataclasses import asdict

import torch
import torch.nn.functional as F

from manuka.data import Batch
from manuka.engine import language_model_loss
from manuka.model import GPTScratch, RMSNorm
from manuka.train import ARCHITECTURES, DEFAULTS


def make_inputs(phase, vocab):
    # Both recipes have 2048 padded positions, but only response tokens contribute to SFT.
    if phase == "sft":
        lengths = torch.arange(64) % 25 + 8
        response = torch.minimum(torch.arange(64) % 9 + 4, lengths - 3)
    else:
        lengths = torch.tensor([512, 512, 256, 96])
        response = lengths - 1
    width = int(lengths.max())
    tokens = torch.randint(5, vocab, (len(lengths), width))
    steps = torch.arange(width)
    mask = steps < lengths[:, None]
    tokens[~mask] = 0
    labels = torch.where(mask & (steps >= (lengths - response)[:, None]), tokens, -100)
    shifted = F.pad(labels[:, 1:], (0, 1), value=-100).flatten()
    positions = (shifted != -100).nonzero().flatten()
    inputs = tokens.masked_fill(steps >= lengths[:, None] - 1, 0)
    batch = Batch(inputs, positions, shifted[positions]).to(torch.device("cuda"))
    return tokens.cuda(), mask.long().cuda(), labels.cuda(), batch


def benchmark(model, phase):
    cfg = DEFAULTS[phase]
    tokens, mask, labels, batch = make_inputs(phase, model.head.out_features)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    norms = [module for module in model.modules() if isinstance(module, RMSNorm)]

    def padded_loss():
        logits = model(tokens, attention_mask=mask)
        pred = logits[:, :-1].contiguous().view(-1, logits.size(-1))
        return F.cross_entropy(
            pred,
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
            label_smoothing=cfg.label_smoothing,
        )

    def step(optimized):
        with torch.autocast("cuda", dtype=dtype):
            if optimized:
                loss = language_model_loss(model, batch, cfg.label_smoothing, cfg.loss_chunk_size)
            else:
                loss = padded_loss()
        loss.backward()

    print(f"{phase} {tuple(tokens.shape)} | {batch.targets.numel()} targets | {dtype}")
    times, peaks = {False: [], True: []}, {False: 0, True: 0}
    for i in range(14):
        for optimized in (False, True) if i % 2 == 0 else (True, False):
            # Only toggle the RMSNorm implementation. Dropout stays active in both runs.
            for norm in norms:
                norm.train(optimized)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            model.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            start.record()
            step(optimized)
            end.record()
            end.synchronize()
            if i >= 2:
                times[optimized].append(start.elapsed_time(end))
                peaks[optimized] = max(peaks[optimized], torch.cuda.max_memory_allocated() / 2**20)
    for mode, values in times.items():
        print(
            f"  {'optimized' if mode else 'original ':9} "
            f"{statistics.median(values):.2f} ms median | {peaks[mode]:.0f} MiB peak"
        )


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("The benchmark requires CUDA")
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    print(torch.cuda.get_device_name(), torch.__version__)
    model = GPTScratch(**asdict(ARCHITECTURES["pretrain"])).cuda().train()
    for phase in ("sft", "pretrain"):
        benchmark(model, phase)
