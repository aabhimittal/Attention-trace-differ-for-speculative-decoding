"""KV-cache-accelerated, fully traced speculative decoding.

Implements the algorithm of Leviathan et al. 2023 (arXiv:2211.17192) with:
- identical logits warping (temperature / top-k / top-p) on draft and target,
  so the scheme stays lossless w.r.t. the warped target distribution;
- DynamicCache reuse across rounds with rollback (cache crop) on rejection;
- full per-position trace: q, p, ratio, min(1, p/q), the uniform draw,
  top-k of both distributions, the residual distribution on rejection;
- optional attention capture: the attention row each model used when
  predicting a position, plus diff metrics between them;
- wall-clock timing split into draft vs target forward time.
"""
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

import torch
import torch.nn.functional as F

from specdec.metrics import attention_row_diff, distribution_diff

try:
    from transformers import DynamicCache
except ImportError:  # pragma: no cover - very old transformers
    DynamicCache = None


# --------------------------------------------------------------------------
# logits warping
# --------------------------------------------------------------------------
def warp_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Turn raw logits into the sampling distribution.

    The SAME warp must be applied to draft and target for the rejection
    scheme to stay lossless — the theorem holds for any fixed transform
    applied to both (paper, App. A.1). temperature<=0 means greedy.
    """
    if temperature <= 0:
        probs = torch.zeros_like(logits)
        probs[logits.argmax()] = 1.0
        return probs
    logits = logits / temperature
    if top_k and top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.shape[-1])).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        cum = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        # keep the smallest prefix with cumulative prob >= top_p
        cut = cum - torch.softmax(sorted_logits, dim=-1) >= top_p
        sorted_logits = sorted_logits.masked_fill(cut, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(
            -1, sorted_idx, sorted_logits
        )
    return F.softmax(logits, dim=-1)


# --------------------------------------------------------------------------
# trace dataclasses
# --------------------------------------------------------------------------
@dataclass
class TopK:
    tokens: list[str]
    probs: list[float]


@dataclass
class AttentionDiff:
    """How draft vs target attended to the context when predicting a position.

    Rows are mean-over-heads, mean-over-layers attention distributions from
    the query position over the preceding context, truncated to the last
    `window` context tokens (metrics are computed on the full rows).
    """
    context_tokens: list[str]
    draft_row: list[float]
    target_row: list[float]
    l1: float
    cosine: float
    js: float


@dataclass
class PositionTrace:
    abs_position: int
    draft_token: str
    draft_token_id: int
    q: float
    p: float
    ratio: float
    accept_prob: float
    u: float
    accepted: bool
    alpha: float                 # sum min(p,q) over the whole vocab
    tv: float                    # 1 - alpha
    kl_qp: float
    js: float
    draft_topk: TopK
    target_topk: TopK
    residual_topk: Optional[TopK] = None
    resampled_token: Optional[str] = None
    resampled_token_id: Optional[int] = None
    attention: Optional[AttentionDiff] = None


@dataclass
class RoundTrace:
    round_index: int
    proposed: int
    accepted: int
    positions: list[PositionTrace] = field(default_factory=list)
    bonus_token: Optional[str] = None
    bonus_token_id: Optional[int] = None
    draft_time_s: float = 0.0
    target_time_s: float = 0.0


@dataclass
class Trace:
    prompt: str
    gamma: int
    temperature: float
    top_k: int
    top_p: float
    seed: int
    draft_name: str = ""
    target_name: str = ""
    rounds: list[RoundTrace] = field(default_factory=list)
    output_text: str = ""
    wall_time_s: float = 0.0

    @property
    def proposed(self) -> int:
        return sum(r.proposed for r in self.rounds)

    @property
    def accepted(self) -> int:
        return sum(r.accepted for r in self.rounds)

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0

    @property
    def tokens_generated(self) -> int:
        return sum(r.accepted + 1 for r in self.rounds)

    @property
    def target_calls(self) -> int:
        return len(self.rounds)

    @property
    def tokens_per_target_call(self) -> float:
        return self.tokens_generated / self.target_calls if self.rounds else 0.0

    @property
    def draft_time_s(self) -> float:
        return sum(r.draft_time_s for r in self.rounds)

    @property
    def target_time_s(self) -> float:
        return sum(r.target_time_s for r in self.rounds)

    def summary(self) -> dict:
        return {
            "proposed": self.proposed,
            "accepted": self.accepted,
            "acceptance_rate": self.acceptance_rate,
            "tokens_generated": self.tokens_generated,
            "target_calls": self.target_calls,
            "tokens_per_target_call": self.tokens_per_target_call,
            "draft_time_s": self.draft_time_s,
            "target_time_s": self.target_time_s,
            "wall_time_s": self.wall_time_s,
            "tokens_per_s": (
                self.tokens_generated / self.wall_time_s if self.wall_time_s else 0.0
            ),
            "mean_alpha": (
                sum(p.alpha for r in self.rounds for p in r.positions)
                / max(1, sum(len(r.positions) for r in self.rounds))
            ),
        }

    def to_dict(self) -> dict:
        d = asdict(self)
        d["summary"] = self.summary()
        return d


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _sample(probs: torch.Tensor, gen: torch.Generator) -> int:
    if (probs > 0).sum() == 1:  # greedy / degenerate: multinomial is overkill
        return int(probs.argmax().item())
    return int(torch.multinomial(probs, 1, generator=gen).item())


def _topk(probs: torch.Tensor, decode: Callable[[int], str], k: int) -> TopK:
    vals, idx = torch.topk(probs, min(k, probs.shape[-1]))
    return TopK(tokens=[decode(int(i)) for i in idx], probs=[float(v) for v in vals])


def _mean_attention_row(attentions, query_index: int) -> Optional[torch.Tensor]:
    """Mean over layers and heads of the attention row at `query_index`.

    `attentions` is the tuple of per-layer tensors [1, heads, q_len, kv_len].
    Returns None when the model didn't materialize attention weights (e.g.
    SDPA/flash implementations — load with attn_implementation="eager").
    """
    rows = [layer[0, :, query_index, :].mean(dim=0)
            for layer in (attentions or []) if layer is not None]
    if not rows:
        return None
    return torch.stack(rows).mean(dim=0)


class _Cache:
    """Thin wrapper: DynamicCache when available, else stateless fallback."""

    def __init__(self, enabled: bool):
        self.enabled = enabled and DynamicCache is not None
        self.cache = DynamicCache() if self.enabled else None

    def seq_length(self) -> int:
        return self.cache.get_seq_length() if self.enabled else 0

    def crop(self, length: int) -> None:
        if self.enabled:
            self.cache.crop(length)

    def forward(self, model, ids: torch.Tensor, output_attentions: bool = False):
        if self.enabled:
            inp = ids[:, self.seq_length():]
            return model(
                inp,
                past_key_values=self.cache,
                use_cache=True,
                output_attentions=output_attentions,
            )
        return model(ids, output_attentions=output_attentions)


# --------------------------------------------------------------------------
# main entry points
# --------------------------------------------------------------------------
@torch.no_grad()
def speculative_decode(
    draft_model,
    target_model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 48,
    gamma: int = 4,
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 1.0,
    seed: int = 0,
    topk_record: int = 8,
    use_cache: bool = True,
    capture_attention: bool = False,
    attention_window: int = 48,
) -> Trace:
    """Generate with speculative decoding, recording the full trace.

    Both models must share `tokenizer`'s vocabulary. With `use_cache` both
    models keep DynamicCaches that are cropped back on rejection, so each
    token is processed exactly once per model (plus the one discarded
    position per rejected round) — the real algorithm, not a demo loop.
    """
    gen = torch.Generator().manual_seed(seed)
    decode = lambda tid: tokenizer.decode([tid])
    trace = Trace(
        prompt=prompt, gamma=gamma, temperature=temperature,
        top_k=top_k, top_p=top_p, seed=seed,
        draft_name=getattr(draft_model, "name_or_path", ""),
        target_name=getattr(target_model, "name_or_path", ""),
    )
    warp = lambda logits: warp_logits(logits, temperature, top_k, top_p)

    ids = tokenizer(prompt, return_tensors="pt").input_ids
    prompt_len = ids.shape[1]
    draft_cache, target_cache = _Cache(use_cache), _Cache(use_cache)
    t0 = time.perf_counter()

    round_index = 0
    while ids.shape[1] - prompt_len < max_new_tokens:
        # ---- draft proposes gamma tokens autoregressively ----------------
        td0 = time.perf_counter()
        draft_ids = ids
        q_dists, draft_attn_rows = [], []
        for _ in range(gamma):
            out = draft_cache.forward(
                draft_model, draft_ids, output_attentions=capture_attention
            )
            q = warp(out.logits[0, -1])
            if capture_attention:
                draft_attn_rows.append(_mean_attention_row(out.attentions, -1))
            tok = _sample(q, gen)
            q_dists.append(q)
            draft_ids = torch.cat([draft_ids, torch.tensor([[tok]])], dim=1)
        proposed_ids = draft_ids[0, ids.shape[1]:].tolist()
        draft_time = time.perf_counter() - td0

        # ---- target verifies all gamma positions in ONE forward pass -----
        tt0 = time.perf_counter()
        t_cache_len = target_cache.seq_length()
        t_out = target_cache.forward(
            target_model, draft_ids, output_attentions=capture_attention
        )
        t_logits = t_out.logits[0]
        # row that predicts the token AT absolute position a sits at a-1;
        # with cache, row index = (a-1) - t_cache_len
        def p_dist(slot: int) -> torch.Tensor:  # slot 0..gamma
            return warp(t_logits[ids.shape[1] - 1 + slot - t_cache_len])
        target_time = time.perf_counter() - tt0

        rt = RoundTrace(
            round_index=round_index, proposed=gamma, accepted=0,
            draft_time_s=draft_time, target_time_s=target_time,
        )
        n_accepted = 0
        rejected = False
        for i, tok in enumerate(proposed_ids):
            q, p = q_dists[i], p_dist(i)
            q_tok, p_tok = float(q[tok]), float(p[tok])
            ratio = p_tok / q_tok if q_tok > 0 else float("inf")
            accept_prob = min(1.0, ratio)
            u = float(torch.rand(1, generator=gen).item())
            accepted = u < accept_prob
            dd = distribution_diff(p, q)
            attention = None
            t_row = None
            if capture_attention:
                # target's row predicting the same position
                t_row = _mean_attention_row(
                    t_out.attentions, ids.shape[1] - 1 + i - t_cache_len
                )
            if capture_attention and t_row is not None and draft_attn_rows[i] is not None:
                d_row = draft_attn_rows[i]
                ad = attention_row_diff(t_row, d_row)
                ctx_len = min(d_row.shape[-1], t_row.shape[-1])
                lo = max(0, ctx_len - attention_window)
                ctx_ids = draft_ids[0, lo:ctx_len].tolist()
                attention = AttentionDiff(
                    context_tokens=[decode(t) for t in ctx_ids],
                    draft_row=[round(float(v), 5) for v in d_row[lo:ctx_len]],
                    target_row=[round(float(v), 5) for v in t_row[lo:ctx_len]],
                    l1=ad["l1"], cosine=ad["cosine"], js=ad["js"],
                )
            pt = PositionTrace(
                abs_position=ids.shape[1] - prompt_len + i,
                draft_token=decode(tok), draft_token_id=tok,
                q=q_tok, p=p_tok, ratio=ratio, accept_prob=accept_prob,
                u=u, accepted=accepted,
                alpha=dd["alpha"], tv=dd["tv"], kl_qp=dd["kl_qp"], js=dd["js"],
                draft_topk=_topk(q, decode, topk_record),
                target_topk=_topk(p, decode, topk_record),
                attention=attention,
            )
            rt.positions.append(pt)
            if accepted:
                n_accepted += 1
                continue
            # rejected: resample from the residual norm(max(p - q, 0))
            rejected = True
            residual = torch.clamp(p - q, min=0.0)
            residual = residual / residual.sum() if residual.sum() > 0 else p
            new_tok = _sample(residual, gen)
            pt.residual_topk = _topk(residual, decode, topk_record)
            pt.resampled_token = decode(new_tok)
            pt.resampled_token_id = new_tok
            ids = torch.cat(
                [ids, torch.tensor([proposed_ids[:i] + [new_tok]]).long()], dim=1
            )
            break
        if not rejected:
            # all gamma accepted: bonus token from the target's extra slot
            bonus = _sample(p_dist(gamma), gen)
            rt.bonus_token, rt.bonus_token_id = decode(bonus), bonus
            ids = torch.cat([ids, torch.tensor([proposed_ids + [bonus]]).long()], dim=1)

        # roll both caches back to the accepted prefix minus one, so the
        # next forward re-feeds exactly the last confirmed token
        draft_cache.crop(ids.shape[1] - 1)
        target_cache.crop(ids.shape[1] - 1)

        rt.accepted = n_accepted
        trace.rounds.append(rt)
        round_index += 1

    trace.wall_time_s = time.perf_counter() - t0
    trace.output_text = tokenizer.decode(ids[0, prompt_len:])
    return trace


@torch.no_grad()
def autoregressive_decode(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 48,
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 1.0,
    seed: int = 0,
    use_cache: bool = True,
) -> dict:
    """Plain target-only sampling baseline with identical warping/seeding.

    Returns {text, tokens, wall_time_s, tokens_per_s} for speed comparison
    against speculative_decode on the same prompt.
    """
    gen = torch.Generator().manual_seed(seed)
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    prompt_len = ids.shape[1]
    cache = _Cache(use_cache)
    t0 = time.perf_counter()
    for _ in range(max_new_tokens):
        out = cache.forward(model, ids)
        probs = warp_logits(out.logits[0, -1], temperature, top_k, top_p)
        tok = _sample(probs, gen)
        ids = torch.cat([ids, torch.tensor([[tok]])], dim=1)
    wall = time.perf_counter() - t0
    return {
        "text": tokenizer.decode(ids[0, prompt_len:]),
        "tokens": max_new_tokens,
        "wall_time_s": wall,
        "tokens_per_s": max_new_tokens / wall if wall else 0.0,
    }
