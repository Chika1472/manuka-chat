"""Calibrate Korean lexical features on training intents and rerank with the v5 decoder."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import sentencepiece as spm
import torch

from ..artifacts import read_line
from ..corpus import special_tokens
from ..engine import save_torch
from ..v3.prepare import sha256
from ..v4.dialogues import data_digest, load_dialogues
from ..v4.embeddings import intent_vectors
from ..v4.intent import fit_intents
from ..v4.response import ResponseHead as PreviousResponseHead
from ..v4.sft_data import response_intents
from .data import checkpoint_holdout
from .exclusion import guard_responses
from .lexical import JAMO_VERSION, LexicalIndex


def _calibrate(keys, texts, labels):
    """Prefer wider training LOO coverage at the precision target. Ties retain v4."""
    index = LexicalIndex(texts)
    semantic = keys @ keys.T
    base = index.base.gram()
    trials = []
    best = None
    for weight in (0.0, index.jamo_weight):
        lexical = index.gram(base_gram=base) if weight else base
        state, report = fit_intents(semantic, lexical, labels)
        supported = report["loo_precision"] >= report["precision_target"]
        priority = (
            supported,
            report["loo_accepted"] if supported else 0,
            report["loo_precision"],
            report["loo_accuracy"],
        )
        trials.append(
            {
                "jamo_weight": weight,
                "loo_accuracy": report["loo_accuracy"],
                "loo_accepted": report["loo_accepted"],
                "loo_precision": report["loo_precision"],
            }
        )
        if best is None or priority > best:
            best = priority
            selected = state, {**report, "jamo_weight": weight, "enabled": supported}
    state, report = selected
    return state, {**report, "lexical_trials": trials}


def fit_response(
    model,
    tokenizer,
    directory: Path,
    output: Path,
    *,
    intermediate_layer: int | None = None,
    held_out: tuple[str, ...] = (),
    dev=(),
) -> dict:
    """Filter both sides of held-out dialogues before building either training kernel."""
    digest = data_digest(directory)
    tokenizer_hash = read_line((output / "manifest.json").read_bytes())["tokenizer_sha256"]
    if hashlib.sha256(tokenizer.serialized_model_proto()).hexdigest() != tokenizer_hash:
        raise ValueError("Dialogue tokenizer does not match the model manifest")
    # A cold export can carry validation intent names even without an index.
    # Preserve them when this function is called directly outside the training CLI.
    config = output / "config.json"
    if config.is_file():
        cfg = json.loads(config.read_text(encoding="utf-8"))
        if cfg.get("model_type") != "manuka_v5":
            raise ValueError("Build the dialogue head in an exported v5 directory")
        inherited = checkpoint_holdout(cfg)
        if inherited and held_out and sorted(held_out) != inherited:
            raise ValueError("The checkpoint's held-out intents must be preserved")
        held_out = held_out or tuple(inherited)
        prepared = cfg.get("training", {}).get("prepared", {})
        dev = list(dev)
        if prepared.get("dialogues_sha256", digest) != digest or prepared.get("source_pairs", {}).get(
            "dev", len(dev)
        ) != len(dev):
            raise ValueError("Expected the original training dialogues and complete replay dev split")
    intents = load_dialogues(directory, tokenizer, model.max_len)
    if not set(held_out).issubset(item.name for item in intents):
        raise ValueError("Unknown held-out dialogue intent")
    examples = response_intents(intents, tokenizer, {"SEP": model.sep}, dev, held_out)
    if len(examples) < 2:
        raise ValueError("At least two training intents must remain after holding out dev")
    guard_responses(examples, tokenizer)
    prompts = [p for item in examples for p in item.prompts]
    labels = torch.tensor([i for i, item in enumerate(examples) for _ in item.prompts])
    # The recurrent span follows the matching layer, so v4's prefix-only encoder is exact.
    keys = intent_vectors(model, prompts, intermediate_layer=intermediate_layer)
    texts = tokenizer.decode([list(p) for p in prompts])
    classifier, report = _calibrate(keys, texts, labels)
    if data_digest(directory) != digest:
        raise ValueError("Dialogue data changed during calibration")
    settings = {
        "data_sha256": digest,
        "intermediate_layer": intermediate_layer,
        "held_out": list(held_out),
        "lexical_version": JAMO_VERSION,
        "jamo_weight": report["jamo_weight"],
        "enabled": report["enabled"],
    }
    artifact = {
        **settings,
        "model_sha256": sha256(output / "model.pt"),
        "matching_layer": model.matching.layer,
        "tokenizer_sha256": tokenizer_hash,
        "keys": keys,
        "texts": texts,
        "answers": [item.answers for item in examples],
        "classifier": classifier,
    }
    save_torch(artifact, output / "dialogue.pt")
    return {
        **settings,
        **report,
        "answers": sum(len(item.answers) for item in examples),
        "artifact_sha256": sha256(output / "dialogue.pt"),
    }


class ResponseHead(PreviousResponseHead):
    """Keep the calibrated v4 score and margin gates, budget checks and seeded reranking."""

    def __init__(self, artifact, model, tokenizer, specials):
        self.model, self.tokenizer, self.specials = model, tokenizer, specials
        self.enabled = artifact["enabled"]
        self.index = LexicalIndex(artifact["texts"], jamo_weight=artifact["jamo_weight"])
        self.keys = artifact["keys"]
        self.classifier = artifact["classifier"]
        self.answers = artifact["answers"]
        self.encoder_options = {"intermediate_layer": artifact["intermediate_layer"]}

    def reply(self, prompt_ids: list[int], *, max_new_tokens: int, seed: int | None) -> list[int] | None:
        if not self.enabled:
            return None
        return super().reply(prompt_ids, max_new_tokens=max_new_tokens, seed=seed)


def load_response(directory: Path, model) -> ResponseHead:
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    meta = cfg["dialogue"]
    path = directory / "dialogue.pt"
    tokenizer = directory / cfg["tokenizer_model"]
    if (
        cfg.get("model_type") != "manuka_v5"
        or tokenizer.name != cfg["tokenizer_model"]
        or not path.is_file()
        or sha256(path) != meta["artifact_sha256"]
    ):
        raise ValueError("Dialogue artifact does not match the v5 configuration")
    prepared = cfg.get("training", {}).get("prepared", {})
    if (
        sorted(meta["held_out"]) != checkpoint_holdout(cfg)
        or ("dialogues_sha256" in prepared and meta["data_sha256"] != prepared["dialogues_sha256"])
        or ("response_intents" in prepared and meta["classes"] != prepared["response_intents"])
    ):
        raise ValueError("Dialogue configuration differs from the prepared training split")
    state = torch.load(path, map_location="cpu", weights_only=True)
    # Read the validated bytes through pathlib so Korean Windows paths work too.
    proto = tokenizer.read_bytes()
    settings = ("data_sha256", "intermediate_layer", "held_out", "jamo_weight", "enabled")
    if (
        not isinstance(state, dict)
        or state.get("matching_layer") != model.matching.layer
        or state.get("lexical_version") != JAMO_VERSION
        or meta.get("lexical_version") != JAMO_VERSION
        or any(k not in meta or k not in state or state[k] != meta[k] for k in settings)
        or state.get("model_sha256") != sha256(directory / "model.pt")
        or state.get("tokenizer_sha256") != hashlib.sha256(proto).hexdigest()
    ):
        raise ValueError("Dialogue head requires its original model, tokenizer and lexical settings")

    n, c = meta["samples"], meta["classes"]
    layer = state["intermediate_layer"]
    width = model.matching.dimension + (1 if layer is None else 2) * model.tok_emb.embedding_dim
    keys, classifier = state["keys"], state["classifier"]
    alpha = classifier["alpha"]
    if (
        c < 2
        or n < c
        or (layer is not None and (type(layer) is not int or not 1 <= layer < model.matching.layer))
        or keys.shape != (n, width)
        or alpha.shape != (n, c)
        or len(state["texts"]) != n
        or len(state["answers"]) != c
        or sum(map(len, state["answers"])) != meta["answers"]
    ):
        raise ValueError("Inconsistent dialogue artifact dimensions")
    if (
        any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in (keys, alpha))
        or not 0 <= classifier["semantic_weight"] <= 1
        or min(classifier["min_score"], classifier["min_margin"]) <= 0
        or any(
            not math.isfinite(classifier[k]) or classifier[k] != meta[k]
            for k in ("semantic_weight", "min_score", "min_margin")
        )
        or state["enabled"] is not (meta["loo_precision"] >= meta["precision_target"])
    ):
        raise ValueError("Invalid dialogue classifier or confidence settings")
    sp = spm.SentencePieceProcessor(model_proto=proto)
    specials = special_tokens(sp)
    vocab = sp.get_piece_size()
    if specials != cfg["special_tokens"] or vocab != model.tok_emb.num_embeddings:
        raise ValueError("Dialogue tokenizer and decoder disagree")
    reserved = set(specials.values())
    for group in state["answers"]:
        if not group or any(
            not answer or any(type(t) is not int or not 0 <= t < vocab or t in reserved for t in answer)
            for answer in group
        ):
            raise ValueError("Expected nonempty dialogue answers with content tokens only")
    return ResponseHead(state, model, sp, specials)
