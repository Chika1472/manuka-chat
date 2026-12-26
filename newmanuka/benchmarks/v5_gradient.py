"""Measure cold reader gradients on the first reversed training comparisons.

Each question contributes its part of the group-mean gradient, including the
shared derivative of the two-prompt losses. Retained fraction is the norm of
their sum divided by the sum of their norms. An undefined cosine or fraction
is null and excluded from group means. reader_grad_norm measures the gradient
of the mean loss, while mean_group_grad_norm averages individual group norms.
No optimizer or parameter update.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

from manuka.v3.prepare import sha256
from manuka.v4.dialogues import data_digest
from manuka.v5.branch import BranchObjective
from manuka.v5.checkpoint import load_model
from manuka.v5.data import checkpoint_tokenizer
from manuka.v5.preferences import load_preferences, validate_pairs
from manuka.v5.reading import validate_read_rank

DATA = Path(__file__).resolve().parents[1] / "data/v5-contrast"


def _terms(scores, objective):
    """Weighted terms in PairedPreferenceObjective and BranchObjective."""
    chosen, rejected, gaps = scores.unbind(dim=1)
    anchor = -objective.sft_weight * chosen.mean()
    single = objective._loss(chosen, rejected)
    paired = objective._paired_loss(chosen, rejected)
    branch = objective.branch_weight * F.softplus(objective.margin - objective.beta * gaps).mean() / 2
    joint = objective.branch_weight * F.softplus(objective.margin - objective.beta * gaps.mean()) / 2
    return {
        "chosen_anchor": anchor,
        "sequence_rank": single - anchor,
        "sequence_contrast": paired - single,
        "branch_rank": branch,
        "branch_contrast": joint,
        "branch_extra": branch + joint,
        "paired": paired,
        "branch": paired + branch + joint,
    }


def _group_gradients(model, rows, specials, objective):
    """One forward and six score derivatives, reused for every loss term."""
    chosen, rejected, gaps = objective.scores_with_gaps(model, rows, specials)
    scores = torch.stack((chosen, rejected, gaps), dim=1)
    params = tuple(model.reader.parameters())
    jacobian = []
    for i, score in enumerate(scores.flatten()):
        grads = torch.autograd.grad(score, params, retain_graph=i + 1 < scores.numel())
        jacobian.append(torch.cat([g.flatten() for g in grads]))
    # Group losses couple the two prompts. Differentiate first, then separate
    # each prompt's contribution by the chain rule. Never score a half group.
    jacobian = torch.stack(jacobian).view(2, 3, -1).cpu().double()
    scores = scores.detach().cpu().requires_grad_()
    terms = _terms(scores, objective)
    result = {}
    for name, loss in terms.items():
        (coeff,) = torch.autograd.grad(loss, scores, retain_graph=True)
        parts = (coeff.double().unsqueeze(-1) * jacobian).sum(dim=1)
        if not torch.isfinite(loss) or not torch.isfinite(parts).all():
            raise FloatingPointError(f"Non-finite {name} loss or reader gradient")
        result[name] = (loss.item(), parts)
    return result


def _cosine(a, b):
    scale = a.norm() * b.norm()
    return (a.dot(b) / scale).clamp(-1, 1).item() if scale else None


def _geometry(parts):
    left, right = parts
    norm = (left + right).norm().item()
    sizes = [left.norm().item(), right.norm().item()]
    return {
        "grad_norm": norm,
        "prompt_norms": sizes,
        "prompt_cosine": _cosine(left, right),
        "retained": norm / sum(sizes) if sum(sizes) else None,
    }


def diagnose(model, pairs, specials, *, objective=BranchObjective()):
    """Summarize reader-only derivatives without touching any .grad buffers."""
    validate_pairs(pairs)
    if len(pairs) > 16:
        raise ValueError("Cold diagnostics allow up to eight groups")
    if model.training or model.reader is None or not all(p.requires_grad for p in model.reader.parameters()):
        raise ValueError("Expected an eval-mode model with a differentiable reader")
    output_mask = torch.cat([
        torch.full((p.numel(),), p is model.reader.out.weight, dtype=torch.bool)
        for p in model.reader.parameters()
    ])
    sums, records = {}, []
    for i in range(0, len(pairs), 2):
        gradients = _group_gradients(model, pairs[i : i + 2], specials, objective)
        record = {}
        for name, (loss, parts) in gradients.items():
            total = parts.sum(dim=0)
            if name in sums:
                sums[name] += total
            else:
                sums[name] = total
            record[name] = {"loss": loss, **_geometry(parts)}
        records.append(record)

    losses = {}
    for name, total in sums.items():
        total /= len(records)
        fields = {}
        for key in ("loss", "grad_norm", "prompt_cosine", "retained"):
            values = [r[name][key] for r in records if r[name][key] is not None]
            fields["mean_group_" + key] = mean(values) if values else None
        losses[name] = {
            "reader_grad_norm": total.norm().item(),
            "out_grad_norm": total[output_mask].norm().item(),
            "other_grad_norm": total[~output_mask].norm().item(),
            **fields,
        }
    return {
        "groups": len(records),
        "objective": asdict(objective),
        "reader_parameters": output_mask.numel(),
        "losses": losses,
        "paired_branch_cosine": _cosine(sums["paired"], sums["branch"]),
        "paired_extra_cosine": _cosine(sums["paired"], sums["branch_extra"]),
        "by_group": [
            {name: row[name] for name in ("paired", "branch_extra", "branch")} for row in records
        ],
    }


def benchmark(base: Path, *, groups=4, read_rank=16, centered_read=None, device="cpu", seed=42):
    if type(groups) is not int or not 1 <= groups <= 8:
        raise ValueError("Expected 1 to 8 reversed training groups")
    validate_read_rank(read_rank)
    if not read_rank:
        raise ValueError("A positive read_rank is required")
    torch.manual_seed(seed)
    model, cfg = load_model(base, read_rank=read_rank, centered_read=centered_read, device=device)
    model.eval().requires_grad_(False)
    model.reader.requires_grad_(True)
    tokenizer = checkpoint_tokenizer(base, cfg)
    pairs = load_preferences(DATA, tokenizer, cfg["special_tokens"], model.max_len, paired=True)
    if len(pairs) < 2 * groups:
        raise ValueError("Not enough reversed training groups")
    return {
        "scope": "First groups of data/v5-contrast in file order. FP32 eval, no updates.",
        "model_sha256": sha256(base / "model.pt"),
        "data_sha256": data_digest(DATA),
        "device": str(device),
        "seed": seed,
        "read_rank": model.read_rank,
        "centered_read": model.centered_read,
        "reader_out_zero": not bool(model.reader.out.weight.detach().count_nonzero()),
        **diagnose(model, pairs[: 2 * groups], cfg["special_tokens"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument(
        "--groups", type=int, default=4, choices=range(1, 9),
        help="First N reversed pairs of questions in data/v5-contrast (default 4)",
    )
    parser.add_argument("--read-rank", type=int, default=16)
    parser.add_argument("--centered-read", action="store_true", default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="New JSON file (default stdout)")
    args = vars(parser.parse_args())
    output = args.pop("output")
    if output is not None and output.exists():
        raise FileExistsError(output)
    report = json.dumps(benchmark(**args), indent=2, allow_nan=False)
    if output is None:
        print(report)
    else:
        with output.open("x", encoding="utf-8") as stream:
            stream.write(report + "\n")


if __name__ == "__main__":
    main()
