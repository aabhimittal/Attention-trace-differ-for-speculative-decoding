"""Distribution and attention comparison metrics."""
import torch


def distribution_diff(p: torch.Tensor, q: torch.Tensor) -> dict:
    """Compare target p vs draft q (both 1-D probability vectors).

    Returns alpha (= sum min(p,q), the expected acceptance probability),
    total variation (= 1 - alpha), KL(q||p), and Jensen-Shannon divergence.
    """
    eps = 1e-12
    alpha = float(torch.minimum(p, q).sum())
    kl_qp = float((q * ((q + eps).log() - (p + eps).log())).sum())
    m = 0.5 * (p + q)
    js = 0.5 * float((p * ((p + eps).log() - (m + eps).log())).sum()) \
       + 0.5 * float((q * ((q + eps).log() - (m + eps).log())).sum())
    return {"alpha": alpha, "tv": 1.0 - alpha, "kl_qp": kl_qp, "js": js}


def attention_row_diff(a: torch.Tensor, b: torch.Tensor) -> dict:
    """Compare two attention rows (1-D, sum to ~1) over the same context.

    L1 distance, cosine similarity, and JSD — how differently the draft and
    target attended to the context when predicting the same position.
    """
    eps = 1e-12
    n = min(a.shape[-1], b.shape[-1])
    a, b = a[..., :n], b[..., :n]
    l1 = float((a - b).abs().sum())
    cos = float(torch.nn.functional.cosine_similarity(a, b, dim=-1))
    m = 0.5 * (a + b)
    js = 0.5 * float((a * ((a + eps).log() - (m + eps).log())).sum()) \
       + 0.5 * float((b * ((b + eps).log() - (m + eps).log())).sum())
    return {"l1": l1, "cosine": cos, "js": js}
