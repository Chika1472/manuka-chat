"""Supervised Korean intent classification and decoder reranking with abstention."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import sentencepiece as spm
import torch

from ..artifacts import read_line
from ..engine import save_torch
from ..v3.prepare import sha256
from .dialogues import data_digest, load_dialogues
from .embeddings import intent_vectors
from .intent import fit_intents, score_intents
from .lexical import LexicalIndex
from .scoring import score_pairs
from .sft_data import response_intents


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
    """Fit only after the chosen residual adapter has been restored."""
    examples = response_intents(
        load_dialogues(directory, tokenizer, model.max_len),
        tokenizer,
        {"SEP": model.sep},
        dev,
        held_out,
    )
    if len(examples) < 2:
        raise ValueError("Intent matching requires at least two training intents after holding out dev")
    prompts = [prompt for item in examples for prompt in item.prompts]
    ids = torch.tensor([i for i, item in enumerate(examples) for _ in item.prompts])
    keys = intent_vectors(model, prompts, intermediate_layer=intermediate_layer)
    texts = tokenizer.decode([list(p) for p in prompts])
    classifier, metrics = fit_intents(keys @ keys.T, LexicalIndex(texts).gram(), ids)
    source_digest = data_digest(directory)
    artifact = {
        "model_sha256": sha256(output / "model.pt"),
        "data_sha256": source_digest,
        "tokenizer_sha256": read_line((output / "manifest.json").read_bytes())["tokenizer_sha256"],
        "keys": keys,
        "texts": texts,
        "answers": [item.answers for item in examples],
        "classifier": classifier,
        "intermediate_layer": intermediate_layer,
    }
    save_torch(artifact, output / "dialogue.pt")
    return {
        "data_sha256": source_digest,
        "artifact_sha256": sha256(output / "dialogue.pt"),
        "answers": sum(len(item.answers) for item in examples),
        "intermediate_layer": intermediate_layer,
        "held_out": list(held_out),
        **metrics,
    }


class ResponseHead:
    """Return None when the free decoder should handle a message."""

    def __init__(self, artifact, model, tokenizer, specials):
        self.model, self.tokenizer, self.specials = model, tokenizer, specials
        self.index = LexicalIndex(artifact["texts"])
        self.keys = artifact["keys"]
        self.classifier = artifact["classifier"]
        self.answers = artifact["answers"]
        layer = artifact.get("intermediate_layer")
        self.encoder_options = {"intermediate_layer": layer} if layer is not None else {}

    @torch.inference_mode()
    def reply(self, prompt_ids: list[int], *, max_new_tokens: int, seed: int | None) -> list[int] | None:
        if not prompt_ids or len(prompt_ids) + 4 > self.model.max_len or max_new_tokens < 1:
            return None
        if any(t in self.specials.values() for t in prompt_ids):
            return None
        query = intent_vectors(self.model, [tuple(prompt_ids)], **self.encoder_options)[0]
        lexical = self.index.query(self.tokenizer.decode(prompt_ids))
        intent, use_bank = score_intents(self.classifier, self.keys @ query, lexical)
        if not bool(use_bank):
            return None

        # Let the same bidirectional decoder choose between distinct answers for
        # this situation. Never truncate a curated answer to meet a token limit.
        prompt = (self.model.bos, *prompt_ids, self.model.sep)
        pairs = [
            (prompt, (*answer, self.specials["EOS"]))
            for answer in self.answers[int(intent)]
            if len(answer) <= max_new_tokens and len(prompt) + len(answer) + 1 <= self.model.max_len
        ]
        if not pairs:
            return None
        scores = score_pairs(self.model, pairs, self.specials)
        logits = scores["combined"] + 1.5 * scores["likelihood"]
        weights = [math.exp((z - logits.max()) / 0.7) for z in logits]
        chosen = random.Random(seed).choices(pairs, weights=weights)[0]
        return list(chosen[1][:-1])


def load_response(directory: Path, model) -> ResponseHead:
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    meta = cfg["dialogue"]
    path = directory / "dialogue.pt"
    tokenizer = directory / cfg["tokenizer_model"]
    if sha256(path) != meta["artifact_sha256"]:
        raise ValueError("Dialogue artifact does not match the v4 configuration")
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if (
        artifact["model_sha256"] != sha256(directory / "model.pt")
        or artifact["tokenizer_sha256"] != sha256(tokenizer)
        or artifact["data_sha256"] != meta["data_sha256"]
    ):
        raise ValueError("Dialogue head requires the original model, tokenizer and intent data")
    n, c = meta["samples"], meta["classes"]
    layer = artifact.get("intermediate_layer")
    width = model.matching.dimension + (1 if layer is None else 2) * model.tok_emb.embedding_dim
    if (
        layer != meta.get("intermediate_layer")
        or (layer is not None and (type(layer) is not int or not 1 <= layer < model.matching.layer))
        or artifact["keys"].shape != (n, width)
        or artifact["classifier"]["alpha"].shape != (n, c)
        or len(artifact["answers"]) != c
        or len(artifact["texts"]) != n
    ):
        raise ValueError("Inconsistent dialogue artifact dimensions")
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
    return ResponseHead(artifact, model, sp, cfg["special_tokens"])
