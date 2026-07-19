"""Statistical losslessness of the single-position accept/resample scheme.

This mirrors, on plain tensors (no models), exactly what
specdec.core.speculative_decode does for a single verified position:

    x ~ q                                   (draft proposes)
    u ~ Uniform(0, 1)
    accept x if u < min(1, p(x)/q(x))
    else resample from norm(max(p - q, 0))  (the residual)

The theorem (Leviathan et al. 2023, Thm 1 / App. A.1) says the marginal
distribution of the emitted token is exactly p, the target distribution,
regardless of q. We validate that empirically here since it is the core
mathematical invariant specdec.core implements.
"""
import torch

VOCAB = 8
N = 20000


def _run_once(p: torch.Tensor, q: torch.Tensor, gen: torch.Generator) -> int:
    x = int(torch.multinomial(q, 1, generator=gen).item())
    u = float(torch.rand(1, generator=gen).item())
    accept_prob = min(1.0, float(p[x] / q[x]) if q[x] > 0 else float("inf"))
    if u < accept_prob:
        return x
    residual = torch.clamp(p - q, min=0.0)
    total = residual.sum()
    residual = residual / total if total > 0 else p
    return int(torch.multinomial(residual, 1, generator=gen).item())


def _empirical_freqs(p: torch.Tensor, q: torch.Tensor, n: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    counts = torch.zeros(VOCAB)
    for _ in range(n):
        counts[_run_once(p, q, gen)] += 1
    return counts / n


def test_lossless_scheme_matches_target_distribution_generic():
    torch.manual_seed(0)
    p = torch.softmax(torch.randn(VOCAB), dim=-1)
    q = torch.softmax(torch.randn(VOCAB), dim=-1)
    freqs = _empirical_freqs(p, q, N, seed=123)
    assert torch.allclose(freqs, p, rtol=0.15, atol=0.02)


def test_lossless_scheme_matches_target_distribution_peaked():
    # a case with substantial disagreement between p and q, including some
    # tokens q assigns near-zero mass but p assigns a lot (forces resampling)
    p = torch.tensor([0.5, 0.2, 0.1, 0.05, 0.05, 0.05, 0.03, 0.02])
    q = torch.tensor([0.05, 0.05, 0.4, 0.3, 0.1, 0.05, 0.03, 0.02])
    p = p / p.sum()
    q = q / q.sum()
    freqs = _empirical_freqs(p, q, N, seed=456)
    assert torch.allclose(freqs, p, rtol=0.2, atol=0.02)


def test_lossless_scheme_identical_p_q_is_pure_passthrough():
    torch.manual_seed(1)
    p = torch.softmax(torch.randn(VOCAB), dim=-1)
    q = p.clone()
    freqs = _empirical_freqs(p, q, N, seed=789)
    assert torch.allclose(freqs, p, rtol=0.15, atol=0.02)


def test_lossless_scheme_disjoint_support_forces_full_resample():
    # q puts all mass on tokens 0-3, p puts all mass on tokens 4-7: every
    # draw is rejected and the output must equal p exactly (== residual).
    q = torch.tensor([0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0])
    p = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.4, 0.3, 0.2, 0.1])
    freqs = _empirical_freqs(p, q, N, seed=999)
    assert torch.allclose(freqs, p, rtol=0.1, atol=0.02)
