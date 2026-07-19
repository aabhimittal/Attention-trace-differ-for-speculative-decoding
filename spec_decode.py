"""Traced speculative decoding (Leviathan et al. 2023, arXiv:2211.17192).

Runs draft-proposes / target-verifies rejection sampling and records the
per-position math: q(x), p(x), the ratio, the uniform draw, the residual
distribution — everything needed to show *why* a token was accepted or
rejected, not just the final speedup number.
"""
from dataclasses import dataclass, field, asdict
from typing import Callable, Optional

import torch
import torch.nn.functional as F


@dataclass
class TopK:
    tokens: list[str]
    probs: list[float]


@dataclass
class PositionTrace:
    """One draft position inside one verification round."""
    abs_position: int          # index in the generated sequence
    draft_token: str
    draft_token_id: int
    q: float                   # draft prob of the proposed token
    p: float                   # target prob of the same token
    ratio: float               # p / q
    accept_prob: float         # min(1, p/q)
    u: float                   # the uniform draw actually used
    accepted: bool
    kl_qp: float               # KL(q || p) of the full distributions
    tv: float                  # total variation distance; alpha = 1 - TV
    alpha: float               # sum_x min(p(x), q(x)) — expected acceptance
    draft_topk: TopK
    target_topk: TopK
    residual_topk: Optional[TopK] = None   # norm(max(p - q, 0)), if rejected
    resampled_token: Optional[str] = None
    resampled_token_id: Optional[int] = None


@dataclass
class RoundTrace:
    """One propose-gamma-tokens / verify-once round."""
    round_index: int
    proposed: int
    accepted: int
    positions: list[PositionTrace] = field(default_factory=list)
    bonus_token: Optional[str] = None      # free token when all gamma accepted
    bonus_token_id: Optional[int] = None


@dataclass
class Trace:
    prompt: str
    gamma: int
    temperature: float
    seed: int
    rounds: list[RoundTrace] = field(default_factory=list)
    output_text: str = ""

    # -- summary stats -------------------------------------------------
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
        # accepted + one correction-or-bonus token per round
        return sum(r.accepted + 1 for r in self.rounds)

    @property
    def target_calls(self) -> int:
        return len(self.rounds)

    @property
    def tokens_per_target_call(self) -> float:
        return self.tokens_generated / self.target_calls if self.rounds else 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["summary"] = {
            "proposed": self.proposed,
            "accepted": self.accepted,
            "acceptance_rate": self.acceptance_rate,
            "tokens_generated": self.tokens_generated,
            "target_calls": self.target_calls,
            "tokens_per_target_call": self.tokens_per_target_call,
        }
        return d


def _sample(probs: torch.Tensor, gen: torch.Generator) -> int:
    return int(torch.multinomial(probs, 1, generator=gen).item())


def _topk(probs: torch.Tensor, decode: Callable[[int], str], k: int = 8) -> TopK:
    vals, idx = torch.topk(probs, k)
    return TopK(tokens=[decode(int(i)) for i in idx], probs=[float(v) for v in vals])


@torch.no_grad()
def speculative_decode(
    draft_model,
    target_model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 48,
    gamma: int = 4,
    temperature: float = 0.8,
    seed: int = 0,
    topk_record: int = 8,
) -> Trace:
    """Generate with speculative decoding, recording a full acceptance trace.

    Both models must share `tokenizer`'s vocabulary.
    """
    gen = torch.Generator().manual_seed(seed)
    decode = lambda tid: tokenizer.decode([tid])
    trace = Trace(prompt=prompt, gamma=gamma, temperature=temperature, seed=seed)

    ids = tokenizer(prompt, return_tensors="pt").input_ids
    prompt_len = ids.shape[1]

    def dist(logits: torch.Tensor) -> torch.Tensor:
        if temperature <= 0:
            probs = torch.zeros_like(logits)
            probs[logits.argmax()] = 1.0
            return probs
        return F.softmax(logits / temperature, dim=-1)

    round_index = 0
    while ids.shape[1] - prompt_len < max_new_tokens:
        # ---- draft proposes gamma tokens autoregressively -------------
        draft_ids = ids.clone()
        q_dists = []
        for _ in range(gamma):
            logits = draft_model(draft_ids).logits[0, -1]
            q = dist(logits)
            tok = _sample(q, gen)
            q_dists.append(q)
            draft_ids = torch.cat([draft_ids, torch.tensor([[tok]])], dim=1)
        proposed_ids = draft_ids[0, ids.shape[1]:].tolist()

        # ---- target verifies all gamma positions in ONE forward pass --
        t_logits = target_model(draft_ids).logits[0]
        # p_dists[i] is the target's distribution at the i-th proposed slot
        p_dists = [dist(t_logits[ids.shape[1] - 1 + i]) for i in range(gamma + 1)]

        rt = RoundTrace(round_index=round_index, proposed=gamma, accepted=0)
        n_accepted = 0
        for i, tok in enumerate(proposed_ids):
            q, p = q_dists[i], p_dists[i]
            q_tok, p_tok = float(q[tok]), float(p[tok])
            ratio = p_tok / q_tok if q_tok > 0 else float("inf")
            accept_prob = min(1.0, ratio)
            u = float(torch.rand(1, generator=gen).item())
            accepted = u < accept_prob
            min_pq = torch.minimum(p, q)
            alpha = float(min_pq.sum())
            kl = float(F.kl_div((p + 1e-12).log(), q, reduction="sum"))
            pt = PositionTrace(
                abs_position=ids.shape[1] - prompt_len + i,
                draft_token=decode(tok), draft_token_id=tok,
                q=q_tok, p=p_tok, ratio=ratio, accept_prob=accept_prob,
                u=u, accepted=accepted,
                kl_qp=kl, tv=1.0 - alpha, alpha=alpha,
                draft_topk=_topk(q, decode, topk_record),
                target_topk=_topk(p, decode, topk_record),
            )
            if accepted:
                n_accepted += 1
                rt.positions.append(pt)
                continue
            # rejected: resample from the residual norm(max(p - q, 0))
            residual = torch.clamp(p - q, min=0.0)
            residual = residual / residual.sum() if residual.sum() > 0 else p
            new_tok = _sample(residual, gen)
            pt.residual_topk = _topk(residual, decode, topk_record)
            pt.resampled_token = decode(new_tok)
            pt.resampled_token_id = new_tok
            rt.positions.append(pt)
            ids = torch.cat(
                [ids, torch.tensor([proposed_ids[:i] + [new_tok]]).long()], dim=1
            )
            break
        else:
            # every proposal accepted: the target's last distribution is a
            # free extra token — gamma + 1 tokens from one target call
            bonus = _sample(p_dists[gamma], gen)
            rt.bonus_token, rt.bonus_token_id = decode(bonus), bonus
            ids = torch.cat([ids, torch.tensor([proposed_ids + [bonus]]).long()], dim=1)

        rt.accepted = n_accepted
        trace.rounds.append(rt)
        round_index += 1

    trace.output_text = tokenizer.decode(ids[0, prompt_len:])
    return trace
