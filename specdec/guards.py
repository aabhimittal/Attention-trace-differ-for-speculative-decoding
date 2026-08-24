"""Production guards: the edge cases that break a decode loop in the field.

A research loop assumes clean inputs. A served one meets: a fp16 target that
emits NaN logits on a long context, a draft whose vocabulary is 32 tokens
wider than the target's after someone added special tokens, a top_p that
masks everything, an empty prompt, a request that must stop on an EOS or a
stop string, and an SLA that says "return in 200 ms or return what you have".

Everything here is pure and tensor-only so it can be tested without models.
"""
from dataclasses import dataclass, field
from typing import Optional, Sequence

import torch


class SpecDecodeError(ValueError):
    """Raised for configurations that cannot produce a valid decode."""


# --------------------------------------------------------------------------
# input validation
# --------------------------------------------------------------------------
def validate_sampling(temperature: float, top_k: int, top_p: float,
                      gamma: int, max_new_tokens: int) -> None:
    """Reject sampling configs that silently degenerate instead of failing."""
    if gamma < 1:
        raise SpecDecodeError(f"gamma must be >= 1, got {gamma}")
    if max_new_tokens < 1:
        raise SpecDecodeError(
            f"max_new_tokens must be >= 1, got {max_new_tokens}")
    if temperature != temperature:  # NaN
        raise SpecDecodeError("temperature is NaN")
    if top_k < 0:
        raise SpecDecodeError(f"top_k must be >= 0, got {top_k}")
    if not 0.0 < top_p <= 1.0:
        raise SpecDecodeError(
            f"top_p must be in (0, 1], got {top_p}; top_p=0 masks every token")


def common_vocab_size(draft_model, target_model, tokenizer=None) -> int:
    """Largest vocabulary both models can score.

    Draft/target pairs in the wild frequently disagree on vocab size — a
    resized embedding for added special tokens, or a padded lm_head for
    tensor-parallel alignment. The rejection scheme only needs the two
    distributions to live on the same support, so we score on the overlap
    and renormalize (see `align_vocab`). Ids above the overlap that the
    tokenizer can still emit are a hard error: they would be unscoreable.
    """
    sizes = []
    for m in (draft_model, target_model):
        cfg = getattr(m, "config", None)
        v = getattr(cfg, "vocab_size", None)
        if v:
            sizes.append(int(v))
    if not sizes:
        raise SpecDecodeError("cannot determine vocab size of the models")
    overlap = min(sizes)
    if tokenizer is not None:
        tok_v = int(getattr(tokenizer, "vocab_size", 0) or 0)
        if tok_v > overlap:
            raise SpecDecodeError(
                f"tokenizer can emit ids up to {tok_v - 1} but the models only "
                f"score {overlap}; draft and target are not vocabulary-compatible"
            )
    return overlap


def align_vocab(probs: torch.Tensor, vocab_size: Optional[int]) -> torch.Tensor:
    """Truncate a probability vector to `vocab_size` and renormalize."""
    if not vocab_size or probs.shape[-1] <= vocab_size:
        return probs
    out = probs[..., :vocab_size]
    total = float(out.sum())
    return out / total if total > 0 else torch.full_like(out, 1.0 / out.shape[-1])


# --------------------------------------------------------------------------
# numerical hardening
# --------------------------------------------------------------------------
def sanitize_logits(logits: torch.Tensor, *, strict: bool = False) -> torch.Tensor:
    """Make logits safe to softmax.

    NaN and +inf are replaced (NaN -> -inf, i.e. "never sample"; +inf ->
    the largest finite value present), which is what a fp16 overflow or a
    corrupt cache actually warrants: drop the poisoned entries rather than
    return a uniform-garbage distribution over the whole vocabulary. With
    `strict=True` a non-finite logit raises instead — the right choice for
    an offline eval where silence hides a real model bug.
    """
    bad = ~torch.isfinite(logits)
    if not bool(bad.any()):
        return logits
    if strict:
        raise SpecDecodeError(
            f"{int(bad.sum())} non-finite logits (NaN/inf) in a forward pass")
    finite = logits[torch.isfinite(logits)]
    hi = float(finite.max()) if finite.numel() else 0.0
    out = logits.clone()
    out[torch.isnan(logits)] = float("-inf")
    out[torch.isposinf(logits)] = hi
    return out


def safe_probs(probs: torch.Tensor) -> torch.Tensor:
    """Guarantee a sampleable distribution.

    An all-masked warp (top_p under a single dominant token plus a hostile
    top_k, or an all-`-inf` logits row) softmaxes to NaN or to all-zeros,
    and `torch.multinomial` then either raises or returns garbage. Fall back
    to uniform so the loop degrades instead of crashing mid-request.
    """
    out = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    out = out.clamp(min=0.0)
    total = float(out.sum())
    if total <= 0:
        return torch.full_like(out, 1.0 / out.shape[-1])
    return out / total


# --------------------------------------------------------------------------
# stopping
# --------------------------------------------------------------------------
@dataclass
class StopCriteria:
    """Why a served generation ends: budget, EOS, a stop string, or a clock.

    `max_time_s` is a soft deadline checked between rounds — speculative
    decoding cannot preempt a target forward pass, so the guarantee is
    "no new round starts after the deadline", not a hard latency cap.
    """
    stop_token_ids: Sequence[int] = field(default_factory=tuple)
    stop_strings: Sequence[str] = field(default_factory=tuple)
    max_time_s: Optional[float] = None
    include_stop_token: bool = True

    def __post_init__(self):
        self.stop_token_ids = tuple(int(t) for t in (self.stop_token_ids or ()))
        self.stop_strings = tuple(s for s in (self.stop_strings or ()) if s)
        if self.max_time_s is not None and self.max_time_s <= 0:
            raise SpecDecodeError("max_time_s must be > 0 when set")

    @classmethod
    def from_tokenizer(cls, tokenizer, **kwargs) -> "StopCriteria":
        """Convenience: stop on the tokenizer's EOS id, plus anything else."""
        eos = getattr(tokenizer, "eos_token_id", None)
        ids = list(kwargs.pop("stop_token_ids", ()) or ())
        if eos is not None:
            ids.append(int(eos))
        return cls(stop_token_ids=ids, **kwargs)

    @property
    def active(self) -> bool:
        return bool(self.stop_token_ids or self.stop_strings
                    or self.max_time_s is not None)

    def token_cut(self, new_token_ids: Sequence[int]) -> Optional[int]:
        """Index one past the last token to keep, or None if no stop token.

        Returns 0 when the very first new token is a stop token and
        `include_stop_token` is False — an empty but valid completion.
        """
        for i, tid in enumerate(new_token_ids):
            if tid in self.stop_token_ids:
                return i + 1 if self.include_stop_token else i
        return None

    def string_cut(self, text: str) -> Optional[int]:
        """Character index at which `text` should be truncated, or None.

        Earliest match wins, so overlapping stop strings behave the way a
        user expects ("\\n\\n" and "\\n\\n\\n" both present -> cut at the first).
        """
        cuts = [text.find(s) for s in self.stop_strings]
        cuts = [c for c in cuts if c >= 0]
        return min(cuts) if cuts else None


__all__ = [
    "SpecDecodeError",
    "StopCriteria",
    "align_vocab",
    "common_vocab_size",
    "safe_probs",
    "sanitize_logits",
    "validate_sampling",
]
