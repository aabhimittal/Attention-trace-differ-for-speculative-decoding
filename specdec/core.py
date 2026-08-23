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
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

import torch
import torch.nn.functional as F

from specdec.guards import (
    SpecDecodeError,
    StopCriteria,
    align_vocab,
    common_vocab_size,
    safe_probs,
    sanitize_logits,
    validate_sampling,
)
from specdec.metrics import attention_row_diff, distribution_diff
from specdec.policy import FixedGamma, expected_speedup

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
    strict: bool = False,
) -> torch.Tensor:
    """Turn raw logits into the sampling distribution.

    The SAME warp must be applied to draft and target for the rejection
    scheme to stay lossless — the theorem holds for any fixed transform
    applied to both (paper, App. A.1). temperature<=0 means greedy.

    Non-finite logits (fp16 overflow, a poisoned cache) are neutralized by
    `guards.sanitize_logits`, and the result is always a sampleable
    distribution even if the warp masks everything (`guards.safe_probs`).
    Pass `strict=True` to raise on non-finite logits instead.
    """
    logits = sanitize_logits(logits, strict=strict)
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
    return safe_probs(F.softmax(logits, dim=-1))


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
    emitted: int = 0              # tokens actually appended by this round
    truncated: bool = False       # round cut short by budget / stop criteria

    @property
    def latency_s(self) -> float:
        return self.draft_time_s + self.target_time_s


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
    stop_reason: str = "max_new_tokens"   # | stop_token | stop_string | deadline
    gamma_policy: str = "fixed"
    policy_info: dict = field(default_factory=dict)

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
        # `emitted` is authoritative: a round can be cut short by the token
        # budget or a stop criterion, in which case accepted+1 overcounts.
        return sum(r.emitted if r.emitted else r.accepted + 1
                   for r in self.rounds)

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

    @property
    def latencies_s(self) -> list[float]:
        return sorted(r.latency_s for r in self.rounds)

    def latency_percentile(self, pct: float) -> float:
        """Per-round latency percentile (nearest-rank) — the SLO number.

        Speculative decoding trades a *worse* per-round tail (gamma draft
        passes then a target pass) for fewer rounds, so mean tok/s alone
        hides what a latency-budgeted service actually feels.
        """
        lat = self.latencies_s
        if not lat:
            return 0.0
        k = min(len(lat) - 1, max(0, int(round(pct / 100.0 * len(lat) + 0.5)) - 1))
        return lat[k]

    def summary(self) -> dict:
        alphas = [p.alpha for r in self.rounds for p in r.positions]
        mean_alpha = sum(alphas) / len(alphas) if alphas else 0.0
        cost_ratio = (
            (self.draft_time_s / self.proposed)
            / (self.target_time_s / len(self.rounds))
            if self.rounds and self.proposed and self.target_time_s > 0
            else 0.0
        )
        mean_gamma = self.proposed / len(self.rounds) if self.rounds else 0.0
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
            "mean_alpha": mean_alpha,
            "mean_gamma": mean_gamma,
            "stop_reason": self.stop_reason,
            "gamma_policy": self.gamma_policy,
            "round_latency_p50_s": self.latency_percentile(50),
            "round_latency_p95_s": self.latency_percentile(95),
            "round_latency_max_s": max(self.latencies_s, default=0.0),
            "round_latency_stdev_s": (
                statistics.stdev(self.latencies_s) if len(self.rounds) > 1 else 0.0
            ),
            "measured_cost_ratio": cost_ratio,
            # model-predicted speedup at the observed alpha / cost ratio;
            # compare against the measured one to spot a mis-set gamma
            "predicted_speedup": expected_speedup(
                mean_alpha, max(1, round(mean_gamma)), cost_ratio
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
    probs = safe_probs(probs)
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
    gamma_policy=None,
    stop: Optional[StopCriteria] = None,
    strict_logits: bool = False,
    align_vocabs: bool = True,
) -> Trace:
    """Generate with speculative decoding, recording the full trace.

    Both models must share `tokenizer`'s vocabulary. With `use_cache` both
    models keep DynamicCaches that are cropped back on rejection, so each
    token is processed exactly once per model (plus the one discarded
    position per rejected round) — the real algorithm, not a demo loop.

    Production knobs:
      gamma_policy   a `specdec.policy` object choosing gamma per round from
                     observed acceptance and measured cost (`gamma` is then
                     only the initial value).
      stop           `guards.StopCriteria`: EOS/stop-token ids, stop strings,
                     and a soft between-rounds deadline.
      strict_logits  raise on NaN/inf logits instead of neutralizing them.
      align_vocabs   score on the draft/target vocabulary overlap when the
                     two lm_heads disagree in width, instead of crashing.

    `max_new_tokens` is an exact cap: the bonus token of the final round is
    dropped rather than overshooting the budget.
    """
    validate_sampling(temperature, top_k, top_p, gamma, max_new_tokens)
    stop = stop or StopCriteria()
    policy = gamma_policy if gamma_policy is not None else FixedGamma(gamma)
    vocab_size = None
    if align_vocabs:
        v = common_vocab_size(draft_model, target_model, tokenizer)
        d_v = int(getattr(getattr(draft_model, "config", None), "vocab_size", 0) or 0)
        t_v = int(getattr(getattr(target_model, "config", None), "vocab_size", 0) or 0)
        if d_v != t_v:
            vocab_size = v
    gen = torch.Generator().manual_seed(seed)
    decode = lambda tid: tokenizer.decode([tid])
    trace = Trace(
        prompt=prompt, gamma=gamma, temperature=temperature,
        top_k=top_k, top_p=top_p, seed=seed,
        draft_name=getattr(draft_model, "name_or_path", ""),
        target_name=getattr(target_model, "name_or_path", ""),
        gamma_policy=getattr(policy, "name", "fixed"),
    )
    warp = lambda logits: align_vocab(
        warp_logits(logits, temperature, top_k, top_p, strict=strict_logits),
        vocab_size,
    )

    ids = tokenizer(prompt, return_tensors="pt").input_ids
    if ids.shape[1] == 0:
        # an empty prompt gives the models nothing to condition on and makes
        # the first cache crop negative; seed with BOS/EOS, as serving stacks do
        bos = getattr(tokenizer, "bos_token_id", None)
        if bos is None:
            bos = getattr(tokenizer, "eos_token_id", None)
        if bos is None:
            raise SpecDecodeError(
                "empty prompt and the tokenizer has no bos/eos token to seed with")
        ids = torch.tensor([[int(bos)]])
    prompt_len = ids.shape[1]
    draft_cache, target_cache = _Cache(use_cache), _Cache(use_cache)
    t0 = time.perf_counter()

    round_index = 0
    while ids.shape[1] - prompt_len < max_new_tokens:
        if stop.max_time_s is not None and time.perf_counter() - t0 >= stop.max_time_s:
            trace.stop_reason = "deadline"
            break
        # gamma is per round: the policy may move it, and the remaining token
        # budget caps it so the round can never overshoot max_new_tokens
        budget = max_new_tokens - (ids.shape[1] - prompt_len)
        g = max(1, min(int(policy.propose(round_index)), budget))

        # ---- draft proposes g tokens autoregressively --------------------
        td0 = time.perf_counter()
        draft_ids = ids
        q_dists, draft_attn_rows = [], []
        for _ in range(g):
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
            round_index=round_index, proposed=g, accepted=0,
            draft_time_s=draft_time, target_time_s=target_time,
        )
        n_accepted = 0
        rejected = False
        for i, tok in enumerate(proposed_ids):
            q, p = q_dists[i], p_dist(i)
            # a token the target's head cannot score (unaligned vocabularies)
            # has target probability 0: always rejected, then resampled from
            # the residual — which is exactly `p` in that case
            q_tok = float(q[tok]) if tok < q.shape[-1] else 0.0
            p_tok = float(p[tok]) if tok < p.shape[-1] else 0.0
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
            n = min(p.shape[-1], q.shape[-1])
            residual = torch.clamp(p[..., :n] - q[..., :n], min=0.0)
            residual = residual / residual.sum() if residual.sum() > 0 else p
            new_tok = _sample(residual, gen)
            pt.residual_topk = _topk(residual, decode, topk_record)
            pt.resampled_token = decode(new_tok)
            pt.resampled_token_id = new_tok
            new_tokens = proposed_ids[:i] + [new_tok]
            break
        if not rejected:
            new_tokens = list(proposed_ids)
            if len(new_tokens) < budget:
                # all g accepted and the budget has room: bonus token from
                # the target's extra slot. At budget the bonus is dropped so
                # max_new_tokens stays an exact cap rather than a soft one.
                bonus = _sample(p_dist(g), gen)
                rt.bonus_token, rt.bonus_token_id = decode(bonus), bonus
                new_tokens.append(bonus)
            else:
                rt.truncated = True

        # ---- stop criteria on the tokens this round would emit -----------
        cut = stop.token_cut(new_tokens)
        if cut is not None and cut < len(new_tokens):
            new_tokens = new_tokens[:cut]
            rt.truncated = True
            trace.stop_reason = "stop_token"
        elif cut is not None:
            trace.stop_reason = "stop_token"
        # keep the trace consistent with what was actually emitted
        if len(new_tokens) < len(rt.positions):
            rt.positions = rt.positions[:len(new_tokens)]
            n_accepted = sum(1 for p in rt.positions if p.accepted)
        if len(new_tokens) <= len(proposed_ids):
            rt.bonus_token, rt.bonus_token_id = None, None

        if new_tokens:
            ids = torch.cat([ids, torch.tensor([new_tokens]).long()], dim=1)
        rt.emitted = len(new_tokens)
        rt.accepted = n_accepted
        trace.rounds.append(rt)
        policy.update(g, n_accepted, draft_time, target_time)

        # roll both caches back to the accepted prefix minus one, so the
        # next forward re-feeds exactly the last confirmed token
        draft_cache.crop(max(1, ids.shape[1] - 1))
        target_cache.crop(max(1, ids.shape[1] - 1))

        round_index += 1
        if trace.stop_reason == "stop_token":
            break
        if stop.stop_strings:
            text_so_far = tokenizer.decode(ids[0, prompt_len:])
            if stop.string_cut(text_so_far) is not None:
                trace.stop_reason = "stop_string"
                break
        if not new_tokens:  # nothing emitted and no stop hit: refuse to spin
            break

    trace.wall_time_s = time.perf_counter() - t0
    text = tokenizer.decode(ids[0, prompt_len:])
    scut = stop.string_cut(text)
    if scut is not None:
        # stop strings are detected on text, not tokens: a stop string can
        # start mid-token, so the text is trimmed while the emitted token
        # counts stay honest about the work actually done
        text = text[:scut]
        trace.stop_reason = "stop_string"
    trace.output_text = text
    trace.policy_info = policy.describe() if hasattr(policy, "describe") else {}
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
    stop: Optional[StopCriteria] = None,
    strict_logits: bool = False,
) -> dict:
    """Plain target-only sampling baseline with identical warping/seeding.

    Honours the same `StopCriteria` as `speculative_decode` so a like-for-like
    comparison is not skewed by one of the two running past an EOS.

    Returns {text, tokens, wall_time_s, tokens_per_s, stop_reason}.
    """
    validate_sampling(temperature, top_k, top_p, 1, max_new_tokens)
    stop = stop or StopCriteria()
    gen = torch.Generator().manual_seed(seed)
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    prompt_len = ids.shape[1]
    cache = _Cache(use_cache)
    t0 = time.perf_counter()
    generated, stop_reason = 0, "max_new_tokens"
    for _ in range(max_new_tokens):
        if stop.max_time_s is not None and time.perf_counter() - t0 >= stop.max_time_s:
            stop_reason = "deadline"
            break
        out = cache.forward(model, ids)
        probs = warp_logits(out.logits[0, -1], temperature, top_k, top_p,
                            strict=strict_logits)
        tok = _sample(probs, gen)
        cut = stop.token_cut([tok])
        if cut == 0:
            stop_reason = "stop_token"
            break
        ids = torch.cat([ids, torch.tensor([[tok]])], dim=1)
        generated += 1
        if cut is not None:
            stop_reason = "stop_token"
            break
    wall = time.perf_counter() - t0
    text = tokenizer.decode(ids[0, prompt_len:])
    scut = stop.string_cut(text)
    if scut is not None:
        text, stop_reason = text[:scut], "stop_string"
    return {
        "text": text,
        "tokens": generated,
        "wall_time_s": wall,
        "tokens_per_s": generated / wall if wall else 0.0,
        "stop_reason": stop_reason,
    }
