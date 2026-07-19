"""specdec — traced speculative decoding with attention diffing.

Instrumented implementation of draft-propose / target-verify rejection
sampling (Leviathan et al. 2023, arXiv:2211.17192) that records the full
per-position acceptance math, KV-cache-accelerated, with optional
attention-trace capture and diffing between draft and target.
"""
from specdec.core import (
    AttentionDiff,
    PositionTrace,
    RoundTrace,
    TopK,
    Trace,
    autoregressive_decode,
    speculative_decode,
    warp_logits,
)
from specdec.metrics import distribution_diff

__version__ = "0.2.0"
__all__ = [
    "AttentionDiff",
    "PositionTrace",
    "RoundTrace",
    "TopK",
    "Trace",
    "autoregressive_decode",
    "speculative_decode",
    "warp_logits",
    "distribution_diff",
]
