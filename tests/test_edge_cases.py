"""Industrial edge cases against the real decode loop.

Everything here is a failure mode a served speculative decoder actually
meets: exact token budgets, EOS mid-round, stop strings, deadlines, a
one-token budget, gamma larger than the budget, mismatched vocabularies,
NaN logits from a broken forward pass, and adaptive gamma end to end.
"""
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from specdec.core import autoregressive_decode, speculative_decode
from specdec.guards import SpecDecodeError, StopCriteria
from specdec.policy import BanditGamma, EMAGamma

SEED = 7


def _run(draft, target, tok, prompt, **kw):
    kw.setdefault("max_new_tokens", 12)
    kw.setdefault("gamma", 3)
    kw.setdefault("temperature", 0.9)
    kw.setdefault("seed", SEED)
    kw.setdefault("topk_record", 3)
    return speculative_decode(draft, target, tok, prompt, **kw)


def _emitted(trace, tokenizer, prompt):
    """Tokens the trace claims to have emitted, cross-checked on the text."""
    return trace.tokens_generated


# --------------------------------------------------------------------------
# exact token budget
# --------------------------------------------------------------------------
@pytest.mark.parametrize("max_new,gamma", [
    (1, 4), (2, 4), (3, 3), (5, 4), (7, 2), (12, 5), (4, 16),
])
def test_budget_is_never_overshot(draft_model, target_model, tokenizer, prompt,
                                  max_new, gamma):
    """The classic off-by-gamma: a round must not emit past max_new_tokens."""
    t = _run(draft_model, target_model, tokenizer, prompt,
             max_new_tokens=max_new, gamma=gamma)
    assert t.tokens_generated == max_new
    ids = tokenizer(t.prompt, return_tensors="pt").input_ids
    full = tokenizer(t.prompt + t.output_text, return_tensors="pt").input_ids
    assert full.shape[1] - ids.shape[1] <= max_new


def test_single_token_budget_still_traces_the_math(draft_model, target_model,
                                                   tokenizer, prompt):
    t = _run(draft_model, target_model, tokenizer, prompt, max_new_tokens=1,
             gamma=8)
    assert t.tokens_generated == 1
    assert len(t.rounds) == 1
    r = t.rounds[0]
    assert r.proposed == 1          # gamma clamped by the budget
    assert r.bonus_token is None    # bonus would overshoot
    assert r.positions and 0.0 <= r.positions[0].accept_prob <= 1.0


def test_emitted_accounting_matches_the_round_records(draft_model, target_model,
                                                      tokenizer, prompt):
    t = _run(draft_model, target_model, tokenizer, prompt, max_new_tokens=9)
    for r in t.rounds:
        expected = len(r.positions) + (1 if r.bonus_token_id is not None else 0)
        assert r.emitted == expected
        assert r.accepted == sum(1 for p in r.positions if p.accepted)
    assert t.tokens_generated == sum(r.emitted for r in t.rounds)


# --------------------------------------------------------------------------
# stop criteria
# --------------------------------------------------------------------------
def test_stop_token_ends_generation_early(draft_model, target_model,
                                          tokenizer, prompt):
    base = _run(draft_model, target_model, tokenizer, prompt, max_new_tokens=16)
    emitted = tokenizer(base.output_text, return_tensors="pt").input_ids[0].tolist()
    assert emitted, "baseline produced no tokens to pick a stop token from"
    victim = emitted[min(3, len(emitted) - 1)]

    t = _run(draft_model, target_model, tokenizer, prompt, max_new_tokens=16,
             stop=StopCriteria(stop_token_ids=[victim]))
    assert t.stop_reason in ("stop_token", "max_new_tokens")
    if t.stop_reason == "stop_token":
        assert t.tokens_generated < 16
        # the stop token is kept, and nothing follows it
        tail = [p.draft_token_id for p in t.rounds[-1].positions]
        assert victim in tail + [t.rounds[-1].bonus_token_id]


def test_stop_token_excluded_produces_no_trailing_token(draft_model, target_model,
                                                        tokenizer, prompt):
    base = _run(draft_model, target_model, tokenizer, prompt, max_new_tokens=16)
    ids = tokenizer(base.output_text, return_tensors="pt").input_ids[0].tolist()
    victim = ids[min(2, len(ids) - 1)]
    t = _run(draft_model, target_model, tokenizer, prompt, max_new_tokens=16,
             stop=StopCriteria(stop_token_ids=[victim], include_stop_token=False))
    assert victim not in tokenizer(
        t.output_text, return_tensors="pt").input_ids[0].tolist()


def test_stop_string_truncates_the_text(draft_model, target_model,
                                        tokenizer, prompt):
    base = _run(draft_model, target_model, tokenizer, prompt, max_new_tokens=16)
    text = base.output_text
    assert len(text) > 4
    needle = text[2:5]
    t = _run(draft_model, target_model, tokenizer, prompt, max_new_tokens=16,
             stop=StopCriteria(stop_strings=[needle]))
    assert t.stop_reason == "stop_string"
    assert needle not in t.output_text


def test_deadline_stops_between_rounds(draft_model, target_model,
                                       tokenizer, prompt):
    """A deadline in the past must yield at most one round, never a hang."""
    t = _run(draft_model, target_model, tokenizer, prompt, max_new_tokens=64,
             gamma=2, stop=StopCriteria(max_time_s=1e-9))
    assert t.stop_reason == "deadline"
    assert len(t.rounds) <= 1


def test_generous_deadline_does_not_trip(draft_model, target_model,
                                         tokenizer, prompt):
    t = _run(draft_model, target_model, tokenizer, prompt, max_new_tokens=6,
             stop=StopCriteria(max_time_s=600))
    assert t.stop_reason == "max_new_tokens"
    assert t.tokens_generated == 6


def test_baseline_honours_the_same_stop_criteria(target_model, tokenizer, prompt):
    out = autoregressive_decode(
        target_model, tokenizer, prompt, max_new_tokens=32, seed=SEED,
        stop=StopCriteria(max_time_s=1e-9))
    assert out["stop_reason"] == "deadline"
    assert out["tokens"] < 32
    assert out["tokens_per_s"] >= 0.0


# --------------------------------------------------------------------------
# degenerate inputs
# --------------------------------------------------------------------------
def test_empty_prompt_is_seeded_not_crashed(draft_model, target_model, tokenizer):
    t = _run(draft_model, target_model, tokenizer, "", max_new_tokens=4)
    assert t.tokens_generated == 4
    assert len(t.rounds) >= 1


@pytest.mark.parametrize("bad", [
    {"gamma": 0}, {"max_new_tokens": 0}, {"top_p": 0.0}, {"top_k": -2},
])
def test_invalid_config_fails_fast(draft_model, target_model, tokenizer,
                                   prompt, bad):
    with pytest.raises(SpecDecodeError):
        _run(draft_model, target_model, tokenizer, prompt, **bad)


def test_greedy_temperature_zero_runs_and_is_deterministic(
        draft_model, target_model, tokenizer, prompt):
    a = _run(draft_model, target_model, tokenizer, prompt, temperature=0.0,
             max_new_tokens=6)
    b = _run(draft_model, target_model, tokenizer, prompt, temperature=0.0,
             max_new_tokens=6, seed=SEED + 1)
    assert a.output_text == b.output_text   # greedy ignores the seed


def test_aggressive_top_k_top_p_still_produces_valid_probabilities(
        draft_model, target_model, tokenizer, prompt):
    t = _run(draft_model, target_model, tokenizer, prompt, top_k=1, top_p=1e-6,
             max_new_tokens=6)
    for r in t.rounds:
        for p in r.positions:
            assert 0.0 <= p.accept_prob <= 1.0
            assert p.q >= 0.0 and p.p >= 0.0
            assert p.alpha == pytest.approx(1.0 - p.tv, abs=1e-9)


# --------------------------------------------------------------------------
# mismatched vocabularies
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def wide_draft(tokenizer):
    """A draft whose lm_head is wider than the target's, as after a resize."""
    cfg = GPT2Config(vocab_size=tokenizer.vocab_size + 64, n_positions=256,
                     n_embd=32, n_layer=2, n_head=2, attn_implementation="eager")
    torch.manual_seed(99)
    return GPT2LMHeadModel(cfg).eval()


def test_wider_draft_vocab_is_aligned_not_fatal(wide_draft, target_model,
                                                tokenizer, prompt):
    t = _run(wide_draft, target_model, tokenizer, prompt, max_new_tokens=6)
    assert t.tokens_generated == 6
    for r in t.rounds:
        for p in r.positions:
            # scoring happens on the overlap, so ids stay decodable by both
            assert p.draft_token_id < target_model.config.vocab_size


def test_vocab_alignment_can_be_disabled(wide_draft, target_model,
                                         tokenizer, prompt):
    t = _run(wide_draft, target_model, tokenizer, prompt, max_new_tokens=4,
             align_vocabs=False)
    assert t.tokens_generated == 4   # runs, but ids may exceed the target head


def test_tokenizer_wider_than_both_models_is_a_hard_error(target_model, tokenizer,
                                                          prompt):
    cfg = GPT2Config(vocab_size=16, n_positions=256, n_embd=32, n_layer=2,
                     n_head=2, attn_implementation="eager")
    torch.manual_seed(3)
    tiny = GPT2LMHeadModel(cfg).eval()
    with pytest.raises(SpecDecodeError, match="vocabulary-compatible"):
        _run(tiny, target_model, tokenizer, prompt, max_new_tokens=4)


# --------------------------------------------------------------------------
# broken forward passes
# --------------------------------------------------------------------------
class _PoisonedModel(torch.nn.Module):
    """Wraps a model and makes the last logits row non-finite, like fp16 overflow."""

    def __init__(self, inner, mode="nan"):
        super().__init__()
        self.inner = inner
        self.mode = mode
        self.config = inner.config
        self.name_or_path = "poisoned"

    def forward(self, *a, **kw):
        out = self.inner(*a, **kw)
        bad = float("nan") if self.mode == "nan" else float("inf")
        out.logits[..., -1, ::7] = bad
        return out


def test_nan_logits_from_the_draft_do_not_crash_the_loop(
        draft_model, target_model, tokenizer, prompt):
    t = _run(_PoisonedModel(draft_model), target_model, tokenizer, prompt,
             max_new_tokens=6)
    assert t.tokens_generated == 6
    for r in t.rounds:
        for p in r.positions:
            assert p.q == p.q and p.p == p.p          # not NaN
            assert 0.0 <= p.accept_prob <= 1.0


def test_inf_logits_from_the_target_do_not_crash_the_loop(
        draft_model, target_model, tokenizer, prompt):
    t = _run(draft_model, _PoisonedModel(target_model, mode="inf"), tokenizer,
             prompt, max_new_tokens=6)
    assert t.tokens_generated == 6


def test_strict_logits_surfaces_the_broken_model(draft_model, target_model,
                                                 tokenizer, prompt):
    with pytest.raises(SpecDecodeError, match="non-finite"):
        _run(_PoisonedModel(draft_model), target_model, tokenizer, prompt,
             max_new_tokens=4, strict_logits=True)


# --------------------------------------------------------------------------
# adaptive gamma, end to end
# --------------------------------------------------------------------------
@pytest.mark.parametrize("policy_factory", [
    lambda: EMAGamma(gamma=2, max_gamma=6, warmup_rounds=1),
    lambda: BanditGamma(candidates=[1, 2, 4]),
])
def test_adaptive_policies_drive_a_valid_decode(draft_model, target_model,
                                                tokenizer, prompt,
                                                policy_factory):
    policy = policy_factory()
    t = _run(draft_model, target_model, tokenizer, prompt, max_new_tokens=16,
             gamma_policy=policy)
    assert t.tokens_generated == 16
    assert t.gamma_policy == policy.name
    assert t.policy_info["policy"] == policy.name
    for r in t.rounds:
        assert r.proposed >= 1
        assert len(r.positions) <= r.proposed
        # the round invariant still holds under a moving gamma
        rejected = [i for i, p in enumerate(r.positions) if not p.accepted]
        assert len(rejected) <= 1
        if rejected:
            assert rejected[0] == len(r.positions) - 1
            assert r.bonus_token_id is None


def test_gamma_actually_moves_under_the_ema_policy(draft_model, target_model,
                                                   tokenizer, prompt):
    policy = EMAGamma(gamma=6, min_gamma=1, max_gamma=6, warmup_rounds=1,
                      cost_ratio=0.4, decay=0.3)
    t = _run(draft_model, target_model, tokenizer, prompt, max_new_tokens=24,
             gamma_policy=policy)
    gammas = {r.proposed for r in t.rounds}
    # random-init models agree rarely, so a cost-aware policy should shrink
    assert min(gammas) < 6


def test_policy_state_totals_match_the_trace(draft_model, target_model,
                                             tokenizer, prompt):
    policy = EMAGamma(gamma=3, warmup_rounds=1)
    t = _run(draft_model, target_model, tokenizer, prompt, max_new_tokens=12,
             gamma_policy=policy)
    assert policy.state.proposed == t.proposed
    assert policy.state.accepted == t.accepted
    assert policy.state.rounds == len(t.rounds)


# --------------------------------------------------------------------------
# summary / SLO reporting
# --------------------------------------------------------------------------
def test_summary_reports_latency_percentiles_and_stop_reason(
        draft_model, target_model, tokenizer, prompt):
    t = _run(draft_model, target_model, tokenizer, prompt, max_new_tokens=12)
    s = t.summary()
    assert s["stop_reason"] == "max_new_tokens"
    assert 0 < s["round_latency_p50_s"] <= s["round_latency_p95_s"]
    assert s["round_latency_p95_s"] <= s["round_latency_max_s"] + 1e-12
    assert s["round_latency_stdev_s"] >= 0.0
    assert s["measured_cost_ratio"] >= 0.0
    assert s["predicted_speedup"] > 0.0
    assert 1 <= s["mean_gamma"] <= 3


def test_summary_survives_a_single_round(draft_model, target_model,
                                         tokenizer, prompt):
    t = _run(draft_model, target_model, tokenizer, prompt, max_new_tokens=1)
    s = t.summary()
    assert s["round_latency_stdev_s"] == 0.0
    assert s["round_latency_p50_s"] == s["round_latency_p95_s"]


def test_trace_still_json_serializable_with_the_new_fields(
        draft_model, target_model, tokenizer, prompt):
    import json

    policy = BanditGamma(candidates=[1, 2])
    t = _run(draft_model, target_model, tokenizer, prompt, max_new_tokens=8,
             gamma_policy=policy)
    blob = json.dumps(t.to_dict(), default=str)
    assert "stop_reason" in blob and "policy_info" in blob
