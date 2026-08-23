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
from specdec.guards import (
    SpecDecodeError,
    StopCriteria,
    safe_probs,
    sanitize_logits,
    validate_sampling,
)
from specdec.metrics import distribution_diff
from specdec.policy import (
    BanditGamma,
    EMAGamma,
    FixedGamma,
    expected_speedup,
    make_policy,
    optimal_gamma,
)

__version__ = "0.3.0"
__all__ = [
    "AttentionDiff",
    "BanditGamma",
    "EMAGamma",
    "FixedGamma",
    "SpecDecodeError",
    "StopCriteria",
    "PositionTrace",
    "RoundTrace",
    "TopK",
    "Trace",
    "autoregressive_decode",
    "speculative_decode",
    "warp_logits",
    "distribution_diff",
    "expected_speedup",
    "make_policy",
    "optimal_gamma",
    "safe_probs",
    "sanitize_logits",
    "validate_sampling",
]
