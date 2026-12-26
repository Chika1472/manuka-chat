"""Teacher-forced reachability under the single-candidate, decoder-only sampling policy.

The path ends at the first divergent answer token, not at the end of the answer.
A branch probability conditions on the supplied prefix even if sampling would
already have rejected that prefix. No samples, retrieval or reranking are used.
"""

from __future__ import annotations

import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import torch

from benchmarks.v5_token_probe import _inputs, _logits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "streamlit-dashboard"))
from manuka_inference import DEFAULT_GENERATION, SENTENCE_END_PATTERN, ManukaGenerator  # noqa: E402


def _interval(scores, token, k, p):
    """Recover a token's probability interval using v4's FP32 CDF and tie fallback."""
    nucleus = 0 < p < 1
    dense = True
    if 0 < k < len(scores):
        values, order = scores.topk(k + 1)
        cutoff = values[k - 1]
        if scores[token] < cutoff:
            return 0.0, "top_k"
        probs, order = values[:k].softmax(0), order[:k]
        dense = bool((cutoff == values[k]) & cutoff.isfinite())
        if nucleus:
            dense |= bool(((probs[1:] == probs[:-1]) & (probs[1:] > 0)).any())
        if dense:
            scores = scores.masked_fill(scores < cutoff, -torch.inf)
    if dense:
        probs = scores.softmax(0)
        if nucleus:
            probs, order = probs.sort(descending=True)
        else:
            order = torch.arange(len(scores), device=scores.device)
    cdf = probs.cumsum(0)
    count = max(1, int((cdf <= p).sum())) if nucleus else len(cdf)
    selected = (order[:count] == token).nonzero()
    if not len(selected):
        return 0.0, "top_p"
    position = int(selected[0, 0])
    lower = float(cdf[position - 1]) if position else 0.0
    probability = (float(cdf[position]) - lower) / float(cdf[count - 1])
    return probability, "kept" if probability > 0 else "zero_mass"


class _Policy(ManukaGenerator):
    """Reuse the dashboard's history, sentence and penalty rules without loading a model."""

    def __init__(self, sp, cfg):
        self.sp = sp
        self.pad, self.bos, self.sep, self.eos, self.unk = (
            cfg["special_tokens"][key] for key in ("PAD", "BOS", "SEP", "EOS", "UNK")
        )
        options = {**DEFAULT_GENERATION, **cfg.get("generation", {})}
        self.settings = {key: options[key] for key in DEFAULT_GENERATION}
        self.sentence_end_regex = re.compile(options.get("sentence_end_pattern", SENTENCE_END_PATTERN))

    def step(self, logits, history, token, limit):
        if len(history) >= limit:
            return 0.0, "max_new_tokens"
        settings = self.settings
        minimum = min(int(settings["min_new_tokens"]), limit)
        allowed = self.can_stop_on_eos(history, minimum, bool(settings["eos_requires_sentence_end"]))
        blocked = self.banned_tokens_for_no_repeat_ngram(history, int(settings["no_repeat_ngram_size"]))
        blocked.update((self.pad, self.bos, self.sep, self.unk))
        if not allowed:
            blocked.add(self.eos)
        scores = torch.as_tensor(logits, dtype=torch.float32).clone()
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Non-finite sampling probe logits")
        scores[list(blocked)] = -torch.inf
        self.apply_repetition_penalty(scores, history, float(settings["repetition_penalty"]))
        scores.div_(max(1e-6, float(settings["temperature"])))
        scores.nan_to_num_(nan=-torch.inf, neginf=-torch.inf)
        if scores.amax().isneginf():
            return float(token == self.eos), "forced_eos"
        if token in blocked:
            if token == self.eos and not allowed:
                return 0.0, "min_new_tokens" if len(history) < minimum else "sentence_end"
            return 0.0, "special" if token in (self.pad, self.bos, self.sep, self.unk) else "no_repeat"
        return _interval(scores, token, int(settings["top_k"] or 0), float(settings["top_p"]))

    def path(self, logits, prefix, target, limit):
        steps = []
        for i, token in enumerate((*prefix, target)):
            prob, reason = self.step(logits[i], list(prefix[:i]), token, limit)
            steps.append({"id": token, "prob": prob, "kept": prob > 0, "reason": reason})
        common = steps[:-1]
        return {
            "first": steps[0],
            "branch": steps[-1],
            "prefix": common,
            "prefix_kept": all(t["kept"] for t in common),
            "prefix_prob": math.prod(t["prob"] for t in common),
            "path_kept": all(t["kept"] for t in steps),
            "path_prob": math.prod(t["prob"] for t in steps),
            "first_rejection": next((i for i, t in enumerate(steps) if not t["kept"]), None),
        }


def _summary(rows):
    sides = [row[key] for row in rows for key in ("prompt_a", "prompt_b")]
    summary = {
        "cases": len(rows),
        "tokens": len(sides),
        "nonempty_prefixes": sum(bool(s["prefix"]) for s in sides),
        "prefix_kept": sum(s["prefix_kept"] for s in sides),
        "mean_prefix_prob": fmean(s["prefix_prob"] for s in sides),
        "path_kept": sum(s["path_kept"] for s in sides),
        "mean_path_prob": fmean(s["path_prob"] for s in sides),
        "both_path_kept": sum(row["prompt_a"]["path_kept"] and row["prompt_b"]["path_kept"] for row in rows),
    }
    for position in ("first", "branch"):
        summary[position + "_kept"] = sum(s[position]["kept"] for s in sides)
        summary["mean_" + position + "_prob"] = fmean(s[position]["prob"] for s in sides)
        summary[position + "_reasons"] = dict(Counter(s[position]["reason"] for s in sides))
    return summary


@torch.inference_mode()
def measure(net, sp, cfg, cases, batch_size=8):
    """Compare first-token, branch-conditional and joint path support for both correct answers."""
    cases = list(cases)
    if net.training or not cases or type(batch_size) is not int or batch_size < 1:
        raise ValueError("Expected an eval decoder, nonempty cases and a positive batch size")
    policy = _Policy(sp, cfg)
    inputs = list(_inputs(cases, sp, cfg))
    rows, groups = [], defaultdict(list)
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start : start + batch_size]
        scores = _logits(net, batch, all_prefixes=True)
        for item, logits in zip(batch, scores, strict=True):
            row = {"id": item.case["id"], "category": item.case["category"]}
            for side, key in enumerate(("prompt_a", "prompt_b")):
                room = cfg["max_len"] - len(item.prompts[side])
                limit = min(room, max(1, int(policy.settings["max_new_tokens"])))
                row[key] = policy.path(logits[side], item.prefix, item.targets[side], limit)
            rows.append(row)
            groups[row["category"]].append(row)
    return {
        "settings": {**policy.settings, "decoder_only": True, "candidate_count": 1},
        "policy": "FP32 CPU sampling intervals, teacher-forced common prefix. Path includes branch token. "
        "Empty prefixes have probability 1. Cached decoding, device tie order and RNG rounding may differ.",
        "overall": _summary(rows),
        "by_category": {name: _summary(group) for name, group in groups.items()},
        "rows": rows,
    }
