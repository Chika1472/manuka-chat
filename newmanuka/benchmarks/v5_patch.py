"""Swap hidden states between two equal-length questions.

    python -m benchmarks.v5_patch MODEL --device cuda --output patch.json

Score the two actual tokens at the first answer divergence. Both directions
run in the same batch. Each intervention starts with an unmodified decoder.
Add --question-control to also swap the entire question before SEP.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import NamedTuple

import torch

from manuka.artifacts import save_json
from manuka.v3.prepare import sha256
from manuka.v5.checkpoint import load_model
from manuka.v5.data import checkpoint_tokenizer
from .v5_sensitivity import DEFAULT_DATA, _pairs, _read_cases


class _Site(NamedTuple):
    module: torch.nn.Module
    visit: int = 0
    after: bool = False


def _sites(net):
    """A block output is before its role offset, identical for both aligned rows."""
    loop, match = net.loop_config, net.matching.layer
    sites = {
        "input": _Site(net.blocks[0]),
        "pre_matching": _Site(net.blocks[match - 1]),
        "post_matching": _Site(net.blocks[match - 1], after=True),
        "first_span_output": _Site(net.blocks[loop.end - 1], after=True),
    }
    if loop.passes > 1:
        # Replacing only this visit's output leaves the host residual anchor intact.
        sites["last_repeat_before_gate"] = _Site(net.blocks[loop.end - 1], loop.passes - 1, True)
    if net.reader is not None:
        sites["pre_reader"] = _Site(net.reader)
    if loop.end < net.n_layers:
        sites["post_span"] = _Site(net.blocks[loop.end])
    last_visit = loop.passes - 1 if loop.end == net.n_layers else 0
    sites["pre_final_block"] = _Site(net.blocks[-1], last_visit)
    sites["pre_final_norm"] = _Site(net.ln_f)
    return sites


def _examples(cases, tokenizer, cfg):
    """Use the same tokenization, reserved IDs and context bounds as sensitivity."""
    examples, skipped = [], []
    for case in cases:
        (qa, a), (_, b), (qb, _), _ = _pairs([case], tokenizer, cfg)
        if len(qa) != len(qb):
            skipped.append({"id": case["id"], "prompt_lengths": [len(qa) - 2, len(qb) - 2]})
            continue
        # Answers end in EOS, so a strict prefix diverges at its EOS token.
        i = next(j for j, (u, v) in enumerate(zip(a, b)) if u != v)
        examples.append({
            "id": case["id"],
            "category": case["category"],
            "sep": len(qa) - 1,
            "current": len(qa) - 1 + i,
            "answer_prefix": list(a[:i]),
            "tokens": [a[i], b[i]],
            "inputs": [qa + a[:i], qb + a[:i]],
        })
    return examples, skipped


def _patch_forward(forward, site, rows, positions, donor_rows):
    """Use simultaneous reads. Never overwrite the other row's source or a loop anchor."""
    visits = 0

    def swap(args):
        nonlocal visits
        visits += 1
        if visits - 1 != site.visit:
            return None
        hidden, *rest = args
        patched = hidden.clone()
        patched[rows, positions] = hidden[donor_rows, positions]
        return (patched, *rest)

    if site.after:
        handle = site.module.register_forward_hook(lambda module, args, output: swap(output))
    else:
        handle = site.module.register_forward_pre_hook(lambda module, args: swap(args))
    try:
        result = forward()
        if visits <= site.visit:
            raise RuntimeError("Patch site was never executed")
        return result
    finally:
        handle.remove()


def _summary(rows):
    if not rows:
        return {"cases": 0, "effects": {}}
    # For each prompt, the target movement is donor margin minus host margin.
    # Project the observed shifts onto those targets without dividing by a
    # near-zero difference on individual cases.
    clean = torch.tensor([r["clean"] for r in rows], dtype=torch.float64)
    target = clean.flip(1) - clean
    weights = target.square().sum(1)
    power = weights.sum().item()
    # Two dominating pairs can make leave-one-out look misleadingly stable.
    ordered = weights.argsort(descending=True, stable=True)
    top_two, rest = ordered[:2], ordered[2:]
    rest_power = weights[rest].sum().item()
    keep = ~torch.eye(len(rows), dtype=torch.bool)
    remaining = (keep * weights).sum(1)
    usable = remaining > 0
    effects = {}
    for name in rows[0]["patched"]:
        patched = torch.tensor([r["patched"][name] for r in rows], dtype=torch.float64)
        shift = patched - clean
        residual = shift - target
        # Check whether one question pair determines the estimated transfer.
        case_terms = (shift * target).sum(1)
        loo = ((keep * case_terms).sum(1)[usable] / remaining[usable]).tolist()
        effects[name] = {
            "recovery": case_terms.sum().item() / power if power else None,
            "leave_one_out_range": [min(loo), max(loo)] if loo else None,
            "without_top_two": case_terms[rest].sum().item() / rest_power if rest_power else None,
            "relative_error": math.sqrt(residual.square().sum().item() / power) if power else None,
            "mean_abs_shift": shift.abs().mean().item(),
            "closer_to_donor": int((residual.abs() < target.abs()).sum()),
        }
    return {
        "cases": len(rows),
        "directions": target.numel(),
        "both_correct": int(((clean[:, 0] > 0) & (clean[:, 1] < 0)).sum()),
        "mean_change": target[:, 1].mean().item(),
        "positive_changes": int((target[:, 1] > 0).sum()),
        "mean_abs_gap": target.abs().mean().item(),
        "largest_case_weight": weights.max().item() / power if power else None,
        "top_two_ids": [rows[i]["id"] for i in top_two.tolist()] if power else [],
        "top_two_weight": weights[top_two].sum().item() / power if power else None,
        "effects": effects,
    }


@torch.inference_mode()
def _measure(net, examples, *, question_control=False):
    if not examples or net.training:
        raise ValueError("Expected at least one aligned case and a decoder in eval mode")
    device = net.head.weight.device
    inputs = [torch.tensor(seq) for row in examples for seq in row["inputs"]]
    # Right padding cannot influence the selected positions of a causal decoder.
    x = torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True, padding_value=net.pad).to(device)
    batch = torch.arange(len(x), device=device)
    donor = batch ^ 1

    def index(key):
        return torch.tensor([e[key] for e in examples], device=device).repeat_interleave(2, dim=0)

    current, sep, tokens = index("current"), index("sep"), index("tokens")
    selections = [("sep", batch, sep), ("current", batch, current)]
    if question_control:
        # Replace every question token, leaving BOS, SEP and answer prefix alone.
        col = torch.arange(x.size(1), device=device)
        questions = (col > 0) & (col < sep[:, None])
        selections.append(("question", *questions.nonzero(as_tuple=True)))

    def forward():
        hidden, _ = net.forward_features(x)
        logits = net.head(hidden[batch, current]).gather(1, tokens)
        return logits[:, 0] - logits[:, 1]

    clean = forward()
    patches, errors = {}, []
    for site_name, site in _sites(net).items():
        for label, rows, position in selections:
            noop = _patch_forward(forward, site, rows, position, rows)
            errors.append((noop - clean).abs().max())
            patches[f"{site_name}/{label}"] = _patch_forward(forward, site, rows, position, rows ^ 1)
    controls = {
        "noop_max_abs_error": torch.stack(errors).max().item(),
        "input_max_abs_error": max(
            (patches[f"input/{k}"] - clean).abs().max().item() for k in ("sep", "current")
        ),
        "late_sep_max_abs_error": (
            patches["pre_final_norm/sep"] - torch.where(sep == current, clean[donor], clean)
        ).abs().max().item(),
        "donor_max_abs_error": (patches["pre_final_norm/current"] - clean[donor]).abs().max().item(),
    }
    if question_control:
        controls["question_input_max_abs_error"] = (
            patches["input/question"] - clean[donor]
        ).abs().max().item()
        controls["late_question_max_abs_error"] = (
            patches["pre_final_norm/question"] - clean
        ).abs().max().item()
    values = torch.stack([clean, *patches.values()], dim=1).view(len(examples), 2, -1).cpu()
    if not values.isfinite().all() or not all(math.isfinite(x) for x in controls.values()):
        raise FloatingPointError("Non-finite patch contrast")
    if max(controls.values()) > 1e-5:
        raise AssertionError(f"Patch controls failed: {controls}")
    rows = []
    for example, scores in zip(examples, values, strict=True):
        rows.append({
            **{k: v for k, v in example.items() if k != "inputs"},
            "clean": scores[:, 0].tolist(),
            "patched": dict(zip(patches, scores[:, 1:].T.tolist(), strict=True)),
        })
    return {
        "controls": controls,
        "overall": _summary(rows),
        "distinct_positions": _summary([r for r in rows if r["sep"] != r["current"]]),
        "coincident_positions": _summary([r for r in rows if r["sep"] == r["current"]]),
        "rows": rows,
    }


def benchmark(model: Path, *, data: Path = DEFAULT_DATA, device="cpu", question_control=False):
    cases, digest = _read_cases(data)
    net, cfg = load_model(model, device=device)
    if cfg["model_type"] != "manuka_v5":
        raise ValueError("Expected an exported v5 model")
    tokenizer = checkpoint_tokenizer(model, cfg)
    examples, skipped = _examples(cases, tokenizer, cfg)
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        with torch.autocast(device_type=device, enabled=False):
            scores = _measure(net.float().eval(), examples, question_control=question_control)
    finally:
        torch.set_float32_matmul_precision(precision)
    return {
        "data": str(data), "data_sha256": digest, "total_cases": len(cases),
        "aligned_cases": len(examples), "excluded_unequal_length": skipped,
        "model_sha256": cfg["training"]["model_sha256"], "config_sha256": sha256(model / "config.json"),
        "tokenizer_sha256": sha256(model / cfg["tokenizer_model"]),
        "loop": cfg["loop"], "matching_layer": net.matching.layer, "n_layers": net.n_layers,
        "read_rank": net.read_rank, "centered_read": net.centered_read, "prompt_rank": net.prompt_rank,
        "device": device, "dtype": "float32", "torch": str(torch.__version__),
        "question_control": question_control,
        "question": "All states between BOS and SEP, excluding both boundaries.",
        "contrast": "logit(token_a) - logit(token_b) for prompt A then B at first divergence, including EOS",
        "mean_change": "Mean contrast(A) - contrast(B). Positive movement alone does not imply both correct.",
        "recovery": "dot(patched-clean, donor-clean) / ||donor-clean||^2 over both directions; not bounded",
        "relative_error": "||patched-donor|| / ||donor-clean||; undefined ratios are null",
        "leave_one_out_range": "Range of recovery after excluding one pair at a time, omitting zero denominators.",
        "without_top_two": "Recovery after removing the two largest absolute clean gaps within this subset.",
        "post_span": "Input of the next block, including any reader applied at the span endpoint.",
        "pre_reader": "Only the query stream is patched. The host's source states remain unchanged.",
        "last_repeat_before_gate": "Patch only the final repeated branch output, keeping the host anchor.",
        "limits": [
            "One site per intervention. Unpatched states and separately saved reader sources stay available.",
            "Single-position and whole-question recoveries need not add to one.",
            "SEP equals current for empty common answer prefixes. Compare sites using distinct_positions.",
            "Pre-final-norm transfer is a positive control, not evidence of learned question use.",
            "Off-distribution activations, selected lengths and first-token contrasts cannot establish reply quality.",
        ],
        **scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--question-control", action="store_true", help="Also swap all question tokens.")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output == args.data.resolve() or output.is_relative_to(args.model.resolve()):
        parser.error("Keep the report outside the checkpoint and separate from its inputs")
    report = benchmark(
        args.model, data=args.data, device=args.device, question_control=args.question_control
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    distinct = report["distinct_positions"]
    print(json.dumps({
        "total_cases": report["total_cases"],
        "aligned_cases": report["aligned_cases"],
        "distinct_positions": distinct["cases"],
        "controls": report["controls"],
        "distinct_recovery": {k: v["recovery"] for k, v in distinct["effects"].items()},
    }))


if __name__ == "__main__":
    main()
