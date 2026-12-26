from __future__ import annotations

import json
import pickle
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sentencepiece as spm
import torch

# Streamlit adds only this dashboard directory when launched by filename.
project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from manuka.v3.model import ManukaV3, expand_cache  # noqa: E402
from manuka.v4.model import ManukaV4, model_from_config  # noqa: E402
from manuka.v4.ranking import character_table  # noqa: E402
from manuka.v4.sampling import sample_filtered  # noqa: E402
from manuka.v4.scoring import character_f1, score_pairs  # noqa: E402


LFS_POINTER_PREFIX = "version https://git-lfs.github.com/spec/v1"
SENTENCE_END_PATTERN = r'[.!?\u3002\uff01\uff1f\u2026~]+[)\]\}"\']*$'
DEFAULT_GENERATION = {
    "max_new_tokens": 192,
    "min_new_tokens": 24,
    "temperature": 0.72,
    "top_p": 0.88,
    "top_k": 60,
    "repetition_penalty": 1.12,
    "no_repeat_ngram_size": 4,
    "eos_requires_sentence_end": True,
    "sentence_end_pattern": SENTENCE_END_PATTERN,
}


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").replace("\u200b", " ").replace("\ufeff", " ").strip())


@dataclass(frozen=True)
class GenerationResult:
    text: str
    token_count: int
    prompt_token_count: int
    elapsed_seconds: float
    device: str
    source: str = "decoder"


class ManukaGenerator:
    def __init__(self, model_dir: str | Path, device: str | None = None, *, decoder_only: bool = False) -> None:
        """Use decoder_only for comparisons without either retrieval artifact."""
        self.model_dir = Path(model_dir).expanduser().resolve()
        with open(self.model_dir / "config.json", encoding="utf-8") as handle:
            self.cfg: dict[str, Any] = json.load(handle)

        requested_device = device or "auto"
        if requested_device == "auto":
            requested_device = "cuda" if torch.cuda.is_available() else "cpu"
        if requested_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was selected, but torch.cuda.is_available() is false.")
        self.device = torch.device(requested_device)

        # Verify v5 weights, manifest and tokenizer before using any artifact.
        is_v5 = self.cfg.get("model_type") == "manuka_v5"
        if is_v5:
            from manuka.v5.checkpoint import load_model
            from manuka.v5.memory import load_memory
            from manuka.v5.response import load_response

            self.model, self.cfg = load_model(self.model_dir, device=self.device)

        tokenizer_name = self.cfg.get("tokenizer_model", "spm32k.model")
        # Passing bytes also supports non-ASCII checkpoint paths on Windows.
        self.sp = spm.SentencePieceProcessor(model_proto=(self.model_dir / tokenizer_name).read_bytes())

        specials = self.cfg.get("special_tokens", {})
        self.pad = self._special_id("<pad>", "PAD", specials, self.sp.pad_id())
        self.bos = self._special_id("<s>", "BOS", specials, self.sp.bos_id())
        self.sep = self._special_id("<sep>", "SEP", specials, self.sp.piece_to_id("<sep>"))
        self.eos = self._special_id("</s>", "EOS", specials, self.sp.eos_id())
        self.unk = self._special_id("<unk>", "UNK", specials, self.sp.unk_id())
        if self.sep < 0:
            raise RuntimeError("Tokenizer/config must define a valid <sep> token.")
        if self.sp.get_piece_size() != int(self.cfg["vocab_size"]):
            raise RuntimeError(
                f"Tokenizer vocab size {self.sp.get_piece_size()} does not match config vocab_size {self.cfg['vocab_size']}."
            )
        self.max_len = int(self.cfg["max_len"])
        self.generation_defaults = {
            **DEFAULT_GENERATION,
            **dict(self.cfg.get("generation", {})),
        }
        sentence_pattern = str(self.generation_defaults.get("sentence_end_pattern", SENTENCE_END_PATTERN))
        self.sentence_end_regex = re.compile(sentence_pattern)

        if not is_v5:
            from manuka.v4.memory import load_memory
            from manuka.v4.response import load_response

            self.model = model_from_config(self.cfg).to(self.device)
            self.model.load_state_dict(self._load_state_dict(self.model_dir / "model.pt"), strict=True)
        self.model.eval()

        self.response = None
        if isinstance(self.model, ManukaV4):
            self.model.enable_fast_inference()
            if not is_v5 and self.model.ranking.character > 0:
                self.model.character_table = character_table(self.sp)
            if not decoder_only and self.cfg.get("dialogue"):
                self.response = load_response(self.model_dir, self.model)
        elif isinstance(self.model, ManukaV3) and self.device.type == "cuda":
            self.model.enable_fast_inference()
        self.memory = None if decoder_only else load_memory(self.model_dir, self.device)

    def _special_id(self, piece: str, key: str, specials: dict[str, int], detected_id: int) -> int:
        if detected_id is not None and detected_id >= 0:
            return int(detected_id)
        return int(specials[key])

    def _load_state_dict(self, path: Path) -> dict[str, torch.Tensor]:
        if path.exists() and path.stat().st_size <= 1024:
            checkpoint_header = path.read_text(encoding="utf-8", errors="ignore")
            if checkpoint_header.startswith(LFS_POINTER_PREFIX):
                raise RuntimeError(
                    f"{path} is a Git LFS pointer, not the real checkpoint. "
                    "Run `git lfs pull` or redeploy after enabling Git LFS for this file."
                )

        try:
            loaded = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            loaded = torch.load(path, map_location="cpu")
        except pickle.UnpicklingError:
            trusted_checkpoints = {
                (Path("/mount/src/manuka-chat/model/manuka-model-0611") / "model.pt").resolve(),
                (Path(__file__).resolve().parent.parent / "model" / "manuka-model-0611" / "model.pt").resolve(),
            }
            if path.resolve() not in trusted_checkpoints:
                raise
            loaded = torch.load(path, map_location="cpu", weights_only=False)

        if isinstance(loaded, dict):
            for key in ("model_state_dict", "state_dict"):
                nested = loaded.get(key)
                if isinstance(nested, dict):
                    loaded = nested
                    break
        if not isinstance(loaded, dict):
            raise TypeError(f"Expected a state dict in {path}")

        if any(str(key).startswith("_orig_mod.") for key in loaded):
            loaded = {str(key).removeprefix("_orig_mod."): value for key, value in loaded.items()}
        return loaded

    def encode_text(self, value: str) -> list[int]:
        return self.sp.encode(clean_text(value), out_type=int)

    def decode_text(self, ids: list[int]) -> str:
        drop = {self.pad, self.bos, self.sep, self.eos, self.unk}
        return self.sp.decode([int(token_id) for token_id in ids if int(token_id) not in drop])

    def banned_tokens_for_no_repeat_ngram(self, generated: list[int], n: int) -> set[int]:
        if n <= 0 or len(generated) < n - 1:
            return set()
        prefix = tuple(generated[-(n - 1) :]) if n > 1 else tuple()
        banned = set()
        for index in range(0, len(generated) - n + 1):
            if tuple(generated[index : index + n - 1]) == prefix:
                banned.add(generated[index + n - 1])
        return banned

    def apply_repetition_penalty(
        self,
        logits: torch.Tensor,
        generated: list[int],
        penalty: float = 1.0,
    ) -> torch.Tensor:
        if penalty <= 1.0:
            return logits
        ids = [t for t in set(generated) if 0 <= t < logits.numel()]
        if ids:
            previous = logits[ids]
            logits[ids] = torch.where(previous < 0, previous * penalty, previous / penalty)
        return logits

    def can_stop_on_eos(
        self,
        generated: list[int],
        min_new_tokens: int,
        eos_requires_sentence_end: bool,
    ) -> bool:
        if len(generated) < min_new_tokens:
            return False
        if not eos_requires_sentence_end:
            return True
        return bool(self.sentence_end_regex.search(self.decode_text(generated).strip()))

    @torch.no_grad()
    def sample_next_token(
        self, logits_row: torch.Tensor, generated: list[int], *, min_new_tokens: int = 24,
        allow_eos: bool = False, rng: torch.Generator | None = None, **options: Any,
    ) -> int:
        return self._sample_batch(
            logits_row[None], [generated], [allow_eos and len(generated) >= min_new_tokens], [rng], **options
        )[0]

    def _sample_batch(
        self, scores, histories, allow_stop, generators, *,
        top_p: float = 0.88, top_k: int = 60, temperature: float = 0.72,
        repetition_penalty: float = 1.12, no_repeat_ngram_size: int = 4, **_: Any,
    ) -> list[int]:
        """Filter all candidates together and transfer only the chosen IDs to the CPU."""
        logits = scores.float().contiguous().clone()
        width = logits.size(1)
        banned, seen = [], []
        for i, history in enumerate(histories):
            blocked = self.banned_tokens_for_no_repeat_ngram(history, int(no_repeat_ngram_size))
            blocked.update((self.pad, self.bos, self.sep, self.unk))
            if not allow_stop[i]:
                blocked.add(self.eos)
            banned.extend(i * width + t for t in blocked if 0 <= t < width)
            seen.extend(i * width + t for t in set(history) if 0 <= t < width)
        logits.view(-1)[banned] = -torch.inf
        self.apply_repetition_penalty(logits.view(-1), seen, float(repetition_penalty))
        logits.div_(max(1e-6, float(temperature)))
        # An all-masked row must terminate without invalidating the other candidates.
        logits.nan_to_num_(nan=-torch.inf, neginf=-torch.inf)
        empty = logits.amax(1).isneginf()
        logits[:, self.eos].masked_fill_(empty, 0.0)
        if isinstance(getattr(self, "model", None), ManukaV4):
            return sample_filtered(logits, generators, top_k=top_k, top_p=top_p)

        if top_k and 0 < top_k < width:
            threshold = logits.topk(int(top_k), dim=-1).values[:, -1:]
            logits.masked_fill_(logits < threshold, -torch.inf)

        probs = logits.softmax(-1)
        order = None
        if 0 < float(top_p) < 1:
            probs, order = probs.sort(dim=-1, descending=True)
            remove = probs.cumsum(-1) > float(top_p)
            remove[:, 0] = False
            probs.masked_fill_(remove, 0)
            probs.div_(probs.sum(-1, keepdim=True))
        samples = torch.stack([
            torch.multinomial(row, 1, generator=rng)
            for row, rng in zip(probs, generators, strict=True)
        ])
        if order is not None:
            samples = order.gather(1, samples)
        return samples.flatten().tolist()

    def _project(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = self.model.head(hidden)
        return logits if self.memory is None else self.memory(hidden, logits)

    def _select_reply(self, prompt_ids: list[int], candidates: list[list[int]]) -> list[int]:
        complete = []
        if len(candidates) > 1 and isinstance(getattr(self, "model", None), ManukaV4):
            if self.model.model_type == "manuka_v5":
                from manuka.v5.quality import shortlist
            else:
                from manuka.v4.quality import shortlist

            complete = shortlist(prompt_ids, candidates, self.eos, self.decode_text)

        # Preserve the original selection for older models and short samples
        # where no candidate reached a usable sentence boundary.
        if not complete:
            unique = list(dict.fromkeys(tuple(ids) for ids in candidates if ids and ids[0] != self.eos))
            if not unique:
                return []
            complete = [ids for ids in unique if ids[-1] == self.eos]
            if not complete:
                return list(unique[0])
            if len(complete) > 1:
                prompt = self.decode_text(prompt_ids)
                distinct = [ids for ids in complete if character_f1(prompt, self.decode_text(ids)) <= 0.6]
                complete = distinct or complete
        if len(complete) == 1:
            answer = complete[0]
        else:
            pairs = [(tuple(prompt_ids), item) for item in complete]
            scores = score_pairs(self.model, pairs, self.cfg["special_tokens"], memory=self.memory)
            # Generated samples can be highly topical yet implausible as full sentences.
            # The same-data control can also select from four samples using forward scores.
            method = "combined" if "combined" in scores else "normalized"
            ranking = scores[method] + 3.0 * scores["likelihood"]
            answer = complete[int(ranking.argmax())]
        return list(answer[:-1])

    @torch.inference_mode()
    def generate_reply(
        self,
        prompt: str,
        *,
        max_ctx: int | None = None,
        max_new_tokens: int | None = None,
        seed: int | None = None,
        candidate_count: int | None = None,
        use_dialogue: bool = True,
        **sampling_kwargs: Any,
    ) -> GenerationResult:
        started_at = time.perf_counter()
        max_ctx = max(4, min(int(max_ctx or self.max_len), self.max_len))
        default_max_new = int(self.generation_defaults["max_new_tokens"])
        max_new_tokens = max(1, min(int(max_new_tokens or default_max_new), max_ctx - 3))
        encoded = self.encode_text(prompt)
        prompt_budget = max_ctx - max_new_tokens - 2
        if getattr(self.model, "model_type", None) == "manuka_v5":
            # Reserve BOS, SEP and one generation slot. Trim the question only
            # after reducing the reply budget to that last slot.
            prompt_budget = min(len(encoded), max_ctx - 3)
            max_new_tokens = min(max_new_tokens, max_ctx - prompt_budget - 2)
        elif isinstance(self.model, ManukaV4) and prompt_budget < len(encoded) <= max_ctx - 4:
            # A short context and a large generation limit used to reduce the
            # question to its last token, even when the full dialogue would fit.
            prompt_budget = len(encoded)
            max_new_tokens = max_ctx - prompt_budget - 2
        prompt_piece_ids = encoded[-prompt_budget:]
        if candidate_count is None:
            candidate_count = int(self.generation_defaults.get("candidate_count", 1))
        if not 1 <= candidate_count <= 8:
            raise ValueError("candidate_count must be between 1 and 8")

        def finish(ids: list[int], source: str = "decoder") -> GenerationResult:
            elapsed = time.perf_counter() - started_at
            return GenerationResult(
                text=self.decode_text(ids).strip(),
                token_count=len(ids),
                prompt_token_count=len(prompt_piece_ids),
                elapsed_seconds=elapsed,
                device=str(self.device),
                source=source,
            )

        if use_dialogue and candidate_count > 1 and self.response is not None:
            # Include the additional EOS target when scoring a curated reply.
            answer_budget = min(max_new_tokens, max_ctx - len(prompt_piece_ids) - 3)
            reply = self.response.reply(prompt_piece_ids, max_new_tokens=answer_budget, seed=seed)
            if reply is not None:
                return finish(reply, "dialogue")

        prompt_ids = [self.bos] + prompt_piece_ids + [self.sep]
        # Appending candidates must not advance the first sample's random stream.
        generators = [
            None if seed is None else torch.Generator(device=self.device).manual_seed((int(seed) + i) % 2**64)
            for i in range(candidate_count)
        ]
        sampling = {**self.generation_defaults, **sampling_kwargs}
        minimum = min(int(sampling["min_new_tokens"]), max_new_tokens)
        sampling["min_new_tokens"] = minimum
        sentence_end = bool(sampling["eos_requires_sentence_end"])

        x = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        if candidate_count > 1 or isinstance(self.model, ManukaV3) or self.memory is not None:
            last = torch.tensor([len(prompt_ids) - 1], device=self.device)
            h, past_kv = self.model.forward_features(x, positions=last, use_cache=True)
            logits = self._project(h).expand(candidate_count, -1)
            if candidate_count > 1:
                past_kv = (
                    past_kv.expand_candidates(candidate_count)
                    if hasattr(past_kv, "expand_candidates")
                    else expand_cache(past_kv, candidate_count)
                )
        else:
            logits, past_kv = self.model(x, attention_mask=torch.ones_like(x), use_cache=True)
            logits = logits[:, -1]

        candidates = [[] for _ in range(candidate_count)]
        for step in range(max_new_tokens):
            allow_stop = [self.can_stop_on_eos(ids, minimum, sentence_end) for ids in candidates]
            next_ids = self._sample_batch(logits, candidates, allow_stop, generators, **sampling)
            for ids, token in zip(candidates, next_ids, strict=True):
                if not ids or ids[-1] != self.eos:
                    ids.append(token)
            if step + 1 == max_new_tokens or all(ids[-1] == self.eos for ids in candidates):
                break
            x = torch.tensor([[ids[-1]] for ids in candidates], dtype=torch.long, device=self.device)
            hidden, past_kv = self.model.forward_features(x, past_kv=past_kv, use_cache=True)
            logits = self._project(hidden[:, -1])

        return finish(self._select_reply(prompt_ids, candidates))

    def info(self) -> dict[str, Any]:
        return {
            "model_type": self.cfg.get("model_type", "gpt_scratch"),
            "device": str(self.device),
            "vocab_size": int(self.cfg["vocab_size"]),
            "d_model": int(self.cfg["d_model"]),
            "n_layers": int(self.cfg["n_layers"]),
            "n_heads": int(self.cfg["n_heads"]),
            "n_kv_heads": int(self.cfg.get("n_kv_heads", self.cfg["n_heads"])),
            "max_len": self.max_len,
            "parameters": sum(parameter.numel() for parameter in self.model.parameters()),
        }
