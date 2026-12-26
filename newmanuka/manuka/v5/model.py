"""Manuka v5 reuses a span of v4 decoder blocks after the retrieval layer."""

from __future__ import annotations

import torch
from torch import nn

from ..config import ModelConfig
from ..model import GPTScratch, _attention_context
from ..v3.model import DialogueCache, ManukaV3, MatchingConfig
from ..v4.model import AdapterConfig, ManukaV4
from ..v4.model import model_from_config as previous_model_from_config
from ..v4.prompt import PromptCache
from ..v4.ranking import RankingConfig
from .centered import CenteredReader
from .loop import LoopConfig
from .reading import QuestionReader, ReadCache, validate_read_rank


class ManukaV5(ManukaV4):
    """Run shared weights at multiple depths with separate per-depth KV histories."""

    model_type = "manuka_v5"
    _role_buffer_bytes = 8 * 1024 * 1024

    def __init__(
        self,
        architecture: ModelConfig,
        matching: MatchingConfig,
        adapter: AdapterConfig = AdapterConfig(),
        *,
        specials: dict,
        ranking: RankingConfig = RankingConfig(),
        gradient_checkpointing: bool = False,
        prompt_rank: int = 0,
        loop: LoopConfig | None = None,
        read_rank: int = 0,
        centered_read: bool = False,
    ):
        validate_read_rank(read_rank)
        if type(centered_read) is not bool or (centered_read and not read_rank):
            raise ValueError("centered_read must be boolean and requires a positive read_rank when enabled")
        if loop is None:
            loop = LoopConfig.default(architecture.n_layers, matching.layer)
        loop.validate(architecture.n_layers, matching.layer)
        super().__init__(
            architecture,
            matching,
            adapter,
            specials=specials,
            ranking=ranking,
            gradient_checkpointing=gradient_checkpointing,
            prompt_rank=prompt_rank,
        )
        self._architecture = architecture
        self._loop_config = loop
        self._schedule = loop.schedule(self.n_layers)
        self._packed_rotary = False
        self._packed_roles = False
        self.loop_gates = nn.Parameter(torch.zeros(loop.passes - 1, architecture.d_model))
        self.read_rank = read_rank
        self.centered_read = centered_read
        reader_cls = CenteredReader if centered_read else QuestionReader
        self.reader = reader_cls(architecture.d_model, read_rank) if read_rank else None
        # A one-pass control may name a span ending before the encoding tap.
        self._read_layer = max(matching.layer, loop.end)
        if "EOS" in specials:
            self.eos = specials["EOS"]

    @property
    def architecture(self) -> ModelConfig:
        return self._architecture

    @property
    def loop_config(self) -> LoopConfig:
        return self._loop_config

    @property
    def effective_depth(self) -> int:
        return len(self._schedule)

    @classmethod
    def from_config(cls, cfg: dict, *, gradient_checkpointing: bool = False):
        kind = cfg.get("model_type")
        if kind not in (ManukaV4.model_type, cls.model_type):
            raise ValueError(f"Expected a v4 or v5 model_type, got {kind!r}")
        # Different spans with equal pass counts have identical parameter shapes.
        # A saved v5 must never silently fall back to a different execution order.
        if kind == cls.model_type and "loop" not in cfg:
            raise ValueError("A v5 checkpoint must specify its loop configuration")
        return cls(
            ModelConfig.from_pretrain(cfg),
            MatchingConfig(**cfg["matching"]),
            AdapterConfig(**cfg.get("adapter", {})),
            specials=cfg["special_tokens"],
            ranking=RankingConfig(**cfg.get("ranking", {})),
            gradient_checkpointing=gradient_checkpointing,
            prompt_rank=cfg.get("prompt_rank", 0),
            loop=LoopConfig(**cfg["loop"]) if "loop" in cfg else None,
            read_rank=cfg.get("read_rank", 0),
            centered_read=cfg.get("centered_read", False),
        )

    def load_v4(self, state: dict):
        """Upgrade complete v4 weights with a neutral reader and loop gates."""
        if "loop_gates" in state:
            raise ValueError("Expected v4 weights without loop gates")
        if any(k.startswith("reader.") for k in state):
            raise ValueError("Expected v4 weights without a reader")
        extra = {"loop_gates": torch.zeros_like(self.loop_gates)}
        if self.reader is not None:
            extra.update(self.reader.state_dict(prefix="reader."))
            extra["reader.out.weight"] = torch.zeros_like(self.reader.out.weight)
        self.load_state_dict({**state, **extra}, strict=True)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if "tok_emb.weight" in state_dict and "head.weight" in state_dict:
            embedding, head = state_dict["tok_emb.weight"], state_dict["head.weight"]
            if not embedding.is_set_to(head) and not torch.equal(embedding, head):
                raise ValueError("The token embedding and vocabulary head must be tied")
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        # assign=True can wrap shared storage in distinct Parameters. Restore
        # identity so optimizers see the embedding only once, even on partial loads.
        if assign and "head.weight" in state_dict:
            self.tok_emb.weight = self.head.weight
        elif assign and "tok_emb.weight" in state_dict:
            self.head.weight = self.tok_emb.weight
        return result

    def enable_fast_inference(self):
        from .kernels import pack_inference

        ManukaV3.enable_fast_inference(self)
        pack_inference(self)

    def _context(self, x, attention_mask, past_kv):
        """Clip only uncached input. Build the same RoPE and causal mask for every pass."""
        if x.ndim != 2 or not x.numel():
            raise ValueError("Expected a non-empty [batch, sequence] token tensor")
        if attention_mask is not None and (
            attention_mask.ndim != 2 or attention_mask.size(0) not in (1, x.size(0))
        ):
            raise ValueError("Expected a [batch, sequence] attention_mask")
        if past_kv is None:
            x = x[:, -self.max_len :]
            past_len = 0
        else:
            if self.reader is not None:
                if not isinstance(past_kv, ReadCache):
                    raise ValueError("The question reader requires a ReadCache for continuations")
                past_kv = past_kv.decoder
            if self.prompt_attention is not None and not isinstance(past_kv, PromptCache):
                raise ValueError("Prompt attention requires a PromptCache for continuations")
            if self.prompt_attention is None and not isinstance(past_kv, DialogueCache):
                raise ValueError("Expected a DialogueCache for continuations without prompt attention")
            if len(past_kv.layers) != self.effective_depth:
                raise ValueError("Expected one KV cache entry per executed block")
            if past_kv.responding.shape != (x.size(0), 1):
                raise ValueError("Expected a dialogue state for each batch row")
            past_len = past_kv.layers[0][0].size(-2)
        return x, _attention_context(self.rope_freqs, attention_mask, past_len, x.size(1))

    def _decode(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_kv: ReadCache | PromptCache | DialogueCache | None = None,
        use_cache: bool = False,
        *,
        reverse_start: int | None = None,
        pool: bool = False,
    ):
        x, context = self._context(x, attention_mask, past_kv)
        inference = not self.training and not torch.is_grad_enabled()
        if (
            inference
            and self._packed_rotary
            and self.tok_emb.weight.dtype == torch.float32
            and not torch.is_autocast_enabled()
        ):
            from .kernels import packed_context

            context = packed_context(context)
        sep = x.eq(self.sep)
        visible = None
        if attention_mask is not None:
            visible = attention_mask[:, -x.size(1) :].bool()
            sep &= visible
        responding = sep.cumsum(1) > 0
        if past_kv is not None:
            responding |= past_kv.responding
        roles = responding.long()
        if reverse_start is not None:
            if type(reverse_start) is not int or not 0 <= reverse_start <= x.size(0):
                raise ValueError("reverse_start must be a batch boundary")
            roles[reverse_start:] += 2
        if pool or self.prompt_attention is not None or self.reader is not None:
            valid = x.ne(self.bos) & x.ne(self.pad)
            if visible is not None:
                valid &= visible
            prefix = valid & ~responding
        # Reuse physical layer offsets across passes, with one gather for small
        # inference chunks. Large batches retain only a single layer's offsets.
        offsets = None
        if inference and self._packed_roles:
            count = (self.n_layers + 1) * roles.numel() * self.roles.size(-1)
            if count * self.roles.element_size() <= self._role_buffer_bytes:
                offsets = self.roles.index_select(1, roles.flatten()).unflatten(1, roles.shape)
        h = self.drop(self.emb_norm(self.tok_emb(x)))
        h = h + (offsets[0] if offsets is not None else self.roles[0][roles])
        embedding = None
        presents = []
        gates = self.loop_gates.tanh().to(h.dtype)
        for slot, (layer, repeat) in enumerate(self._schedule):
            if repeat and layer == self.loop_config.start:
                anchor = h
            previous = past_kv.layers[slot] if past_kv is not None else None
            h, present = self._run_block(self.blocks[layer - 1], h, context, previous, use_cache)
            h = h + (offsets[layer] if offsets is not None else self.roles[layer][roles])
            if repeat and layer == self.loop_config.end:
                # Gate the whole repeated residual. A zero gate preserves v4
                # while still exposing the candidate delta to its gradient.
                h = torch.lerp(anchor, h, gates[repeat - 1])
                del anchor  # Free this span's input before running the remaining tail in inference.
            if use_cache:
                presents.append(present)
            if layer == self.matching.layer:
                if pool:
                    embedding = self._pool(h, prefix)
                if self.reader is not None:
                    source = h
            if (
                self.reader is not None
                and layer == self._read_layer
                and repeat == self.loop_config.passes - 1
            ):
                h, read_keys, read_values, read_valid = self.reader(
                    h, source, prefix, valid & responding, past_kv
                )
                del source

        cache = None
        if self.prompt_attention is not None:
            past = past_kv.decoder if isinstance(past_kv, ReadCache) else past_kv
            h, keys, values, prefix = self.prompt_attention(h, prefix, valid & responding, past)
            if use_cache:
                cache = PromptCache(presents, responding[:, -1:], keys, values, prefix)
        elif use_cache:
            cache = DialogueCache(presents, responding[:, -1:])
        if use_cache and self.reader is not None:
            cache = ReadCache(cache, read_keys, read_values, read_valid)
        return h, cache, embedding


def model_from_config(cfg: dict) -> GPTScratch:
    """Dispatch v5 and leave every earlier checkpoint format to its original loader."""
    if cfg.get("model_type") == ManukaV5.model_type:
        return ManukaV5.from_config(cfg)
    return previous_model_from_config(cfg)
