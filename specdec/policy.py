"""Adaptive draft-length (gamma) policies.

A fixed gamma is the wrong choice in production: acceptance rate swings
wildly across a single generation (boilerplate prefixes accept ~everything,
factual/entity spans accept almost nothing), and every rejected draft token
is wasted draft compute. These policies pick gamma per round from what the
trace has already observed.

All policies implement the same two-method protocol:

    g = policy.propose(round_index)      # draft length for the next round
    policy.update(proposed, accepted, draft_time_s, target_time_s)

`speculative_decode(..., gamma_policy=...)` drives them; they are ordinary
objects so they can also be unit-tested or driven by a serving loop.
"""
import math
from dataclasses import dataclass


def expected_tokens_per_round(alpha: float, gamma: int) -> float:
    """E[tokens emitted] for one round at acceptance rate `alpha`.

    Leviathan et al. 2023 Eq. 1: (1 - alpha^(gamma+1)) / (1 - alpha).
    """
    if gamma < 1:
        return 1.0
    a = min(max(alpha, 0.0), 1.0)
    if a >= 1.0 - 1e-12:
        return float(gamma + 1)
    return (1.0 - a ** (gamma + 1)) / (1.0 - a)


def expected_speedup(alpha: float, gamma: int, cost_ratio: float) -> float:
    """Wall-clock speedup over target-only decoding.

    `cost_ratio` = (draft forward cost) / (target forward cost), i.e. `c` in
    the paper. One round costs `gamma * c + 1` target-equivalents and emits
    `expected_tokens_per_round` tokens.
    """
    c = max(cost_ratio, 0.0)
    return expected_tokens_per_round(alpha, gamma) / (gamma * c + 1.0)


def optimal_gamma(alpha: float, cost_ratio: float, max_gamma: int = 16) -> int:
    """argmax over gamma in [1, max_gamma] of `expected_speedup`.

    Closed form exists only for special cases; max_gamma is tiny, so scan.
    """
    best_g, best_v = 1, -1.0
    for g in range(1, max(1, max_gamma) + 1):
        v = expected_speedup(alpha, g, cost_ratio)
        if v > best_v:
            best_g, best_v = g, v
    return best_g


@dataclass
class PolicyState:
    """What every policy accumulates; also what a trace reports back."""
    rounds: int = 0
    proposed: int = 0
    accepted: int = 0
    draft_time_s: float = 0.0
    target_time_s: float = 0.0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0

    @property
    def cost_ratio(self) -> float:
        """Measured per-token draft cost relative to one target forward."""
        if self.target_time_s <= 0 or self.proposed <= 0:
            return 0.0
        per_draft_token = self.draft_time_s / self.proposed
        per_target_call = self.target_time_s / max(1, self.rounds)
        return per_draft_token / per_target_call if per_target_call > 0 else 0.0


class FixedGamma:
    """Baseline policy: always propose the same gamma."""

    name = "fixed"

    def __init__(self, gamma: int = 4):
        if gamma < 1:
            raise ValueError("gamma must be >= 1")
        self.gamma = int(gamma)
        self.state = PolicyState()

    def propose(self, round_index: int = 0) -> int:
        return self.gamma

    def update(self, proposed: int, accepted: int,
               draft_time_s: float = 0.0, target_time_s: float = 0.0) -> None:
        s = self.state
        s.rounds += 1
        s.proposed += proposed
        s.accepted += accepted
        s.draft_time_s += draft_time_s
        s.target_time_s += target_time_s

    def describe(self) -> dict:
        return {"policy": self.name, "gamma": self.gamma,
                "acceptance_rate": self.state.acceptance_rate}


class EMAGamma(FixedGamma):
    """Track acceptance with an EMA, re-solve the optimal gamma each round.

    Novel bit vs. a plain "accept-rate thermostat": the target is not a
    hand-tuned threshold ladder but the argmax of the paper's own speedup
    model, fed with the *measured* draft/target cost ratio, so the policy
    adapts to the hardware it is actually running on as well as to the text.
    """

    name = "ema"

    def __init__(self, gamma: int = 4, decay: float = 0.7, min_gamma: int = 1,
                 max_gamma: int = 12, cost_ratio: float | None = None,
                 warmup_rounds: int = 2):
        super().__init__(gamma)
        if not 0.0 <= decay < 1.0:
            raise ValueError("decay must be in [0, 1)")
        if min_gamma < 1 or max_gamma < min_gamma:
            raise ValueError("need 1 <= min_gamma <= max_gamma")
        self.decay = decay
        self.min_gamma, self.max_gamma = int(min_gamma), int(max_gamma)
        self.fixed_cost_ratio = cost_ratio
        self.warmup_rounds = int(warmup_rounds)
        self.alpha_ema: float | None = None
        self.current = min(max(int(gamma), self.min_gamma), self.max_gamma)

    def propose(self, round_index: int = 0) -> int:
        return self.current

    def update(self, proposed: int, accepted: int,
               draft_time_s: float = 0.0, target_time_s: float = 0.0) -> None:
        super().update(proposed, accepted, draft_time_s, target_time_s)
        if proposed > 0:
            # per-token acceptance observed this round; a round that ends in a
            # rejection still contributes its accepted prefix
            obs = accepted / proposed
            self.alpha_ema = obs if self.alpha_ema is None else (
                self.decay * self.alpha_ema + (1.0 - self.decay) * obs
            )
        if self.state.rounds < self.warmup_rounds or self.alpha_ema is None:
            return
        c = self.fixed_cost_ratio
        if c is None:
            c = self.state.cost_ratio
        g = optimal_gamma(self.alpha_ema, c, self.max_gamma)
        self.current = min(max(g, self.min_gamma), self.max_gamma)

    def describe(self) -> dict:
        return {"policy": self.name, "gamma": self.current,
                "alpha_ema": self.alpha_ema,
                "cost_ratio": self.fixed_cost_ratio
                if self.fixed_cost_ratio is not None else self.state.cost_ratio,
                "acceptance_rate": self.state.acceptance_rate}


@dataclass
class _Arm:
    pulls: int = 0
    total_reward: float = 0.0

    @property
    def mean(self) -> float:
        return self.total_reward / self.pulls if self.pulls else 0.0


class BanditGamma(FixedGamma):
    """UCB1 over a discrete set of gammas, rewarded by measured throughput.

    Model-free alternative to `EMAGamma`: makes no assumption that the
    speedup model holds (it does not, once batching, cache pressure, or a
    draft model with a different context length enter the picture). Reward
    for a round is emitted tokens per second, min-max normalized online.
    """

    name = "bandit"

    def __init__(self, candidates: list[int] | None = None,
                 exploration: float = 1.4, gamma: int = 4):
        super().__init__(gamma)
        cands = sorted({int(g) for g in (candidates or [1, 2, 4, 6, 8])})
        if not cands or cands[0] < 1:
            raise ValueError("candidates must be non-empty positive ints")
        self.candidates = cands
        self.exploration = float(exploration)
        self.arms: dict[int, _Arm] = {g: _Arm() for g in cands}
        self._pending = cands[0]
        self._lo = float("inf")
        self._hi = float("-inf")

    def propose(self, round_index: int = 0) -> int:
        unpulled = [g for g in self.candidates if self.arms[g].pulls == 0]
        if unpulled:
            self._pending = unpulled[0]
            return self._pending
        total = sum(a.pulls for a in self.arms.values())
        self._pending = max(
            self.candidates,
            key=lambda g: self.arms[g].mean
            + self.exploration * math.sqrt(math.log(total) / self.arms[g].pulls),
        )
        return self._pending

    def update(self, proposed: int, accepted: int,
               draft_time_s: float = 0.0, target_time_s: float = 0.0) -> None:
        super().update(proposed, accepted, draft_time_s, target_time_s)
        elapsed = draft_time_s + target_time_s
        emitted = accepted + 1
        raw = emitted / elapsed if elapsed > 0 else float(emitted)
        self._lo, self._hi = min(self._lo, raw), max(self._hi, raw)
        span = self._hi - self._lo
        reward = 0.5 if span <= 0 else (raw - self._lo) / span
        arm = self.arms[self._pending]
        arm.pulls += 1
        arm.total_reward += reward

    def describe(self) -> dict:
        return {"policy": self.name,
                "arms": {g: {"pulls": a.pulls, "mean_reward": a.mean}
                         for g, a in self.arms.items()},
                "acceptance_rate": self.state.acceptance_rate}


POLICIES = {"fixed": FixedGamma, "ema": EMAGamma, "bandit": BanditGamma}


def make_policy(name: str, **kwargs):
    """Build a policy by name (`fixed`, `ema`, `bandit`) for CLI/config use."""
    try:
        cls = POLICIES[name]
    except KeyError:
        raise ValueError(
            f"unknown gamma policy {name!r}; choose from {sorted(POLICIES)}"
        ) from None
    return cls(**kwargs)


__all__ = [
    "BanditGamma",
    "EMAGamma",
    "FixedGamma",
    "PolicyState",
    "POLICIES",
    "expected_speedup",
    "expected_tokens_per_round",
    "make_policy",
    "optimal_gamma",
]
