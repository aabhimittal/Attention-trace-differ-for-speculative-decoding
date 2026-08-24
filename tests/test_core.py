"""Invariant tests for specdec.core.speculative_decode / autoregressive_decode."""
import json
import math

import pytest
import torch

from specdec.core import autoregressive_decode, speculative_decode

GAMMA = 3
TEMPERATURE = 0.9
SEED = 42
MAX_NEW_TOKENS = 14


@pytest.fixture(scope="module")
def base_trace(draft_model, target_model, tokenizer, prompt):
    return speculative_decode(
        draft_model, target_model, tokenizer, prompt,
        max_new_tokens=MAX_NEW_TOKENS, gamma=GAMMA, temperature=TEMPERATURE,
        top_k=0, top_p=1.0, seed=SEED, topk_record=4,
        use_cache=True, capture_attention=False,
    )


def test_at_most_one_rejection_per_round_and_it_is_last(base_trace):
    for r in base_trace.rounds:
        rejected_idx = [i for i, p in enumerate(r.positions) if not p.accepted]
        assert len(rejected_idx) <= 1
        if rejected_idx:
            assert rejected_idx[0] == len(r.positions) - 1


def test_bonus_token_iff_no_rejection(base_trace):
    for r in base_trace.rounds:
        any_rejected = any(not p.accepted for p in r.positions)
        if any_rejected:
            assert r.bonus_token is None
            assert r.bonus_token_id is None
        elif r.truncated:
            # last round at the token budget: the bonus is dropped so
            # max_new_tokens stays an exact cap (see specdec.core)
            assert r.bonus_token is None
            assert r.emitted == len(r.positions)
        else:
            assert r.bonus_token is not None
            assert r.bonus_token_id is not None


def test_accept_prob_equals_min_one_ratio(base_trace):
    for r in base_trace.rounds:
        for p in r.positions:
            expected = 1.0 if p.ratio == float("inf") else min(1.0, p.ratio)
            assert p.accept_prob == pytest.approx(expected, abs=1e-6)


def test_accepted_equals_u_less_than_accept_prob(base_trace):
    for r in base_trace.rounds:
        for p in r.positions:
            assert p.accepted == (p.u < p.accept_prob)


def test_rejected_positions_have_residual_and_resample(base_trace):
    for r in base_trace.rounds:
        for p in r.positions:
            if p.accepted:
                assert p.residual_topk is None
                assert p.resampled_token_id is None
                assert p.resampled_token is None
            else:
                assert p.residual_topk is not None
                assert p.resampled_token_id is not None
                assert p.resampled_token is not None


def test_abs_position_strictly_increasing(base_trace):
    # Strictly increasing across the whole trace. Note it need not be
    # consecutive: an all-accepted round emits an extra "bonus" token that
    # advances the absolute position but has no PositionTrace of its own
    # (only rt.bonus_token), so the tracked sequence can skip by 2 there.
    positions = [p.abs_position for r in base_trace.rounds for p in r.positions]
    assert len(positions) > 0
    for a, b in zip(positions, positions[1:]):
        assert b > a


def test_to_dict_json_serializable(base_trace):
    d = base_trace.to_dict()
    s = json.dumps(d, default=str)
    assert isinstance(s, str)
    assert "summary" in d
    assert d["summary"]["proposed"] == base_trace.proposed
    assert d["summary"]["accepted"] == base_trace.accepted


def test_acceptance_rate_and_tokens_per_call_consistent(base_trace):
    assert 0.0 <= base_trace.acceptance_rate <= 1.0
    assert base_trace.tokens_per_target_call == pytest.approx(
        base_trace.tokens_generated / base_trace.target_calls, abs=1e-9
    )


def test_cache_equivalence(draft_model, target_model, tokenizer, prompt):
    trace_cached = speculative_decode(
        draft_model, target_model, tokenizer, prompt,
        max_new_tokens=MAX_NEW_TOKENS, gamma=GAMMA, temperature=TEMPERATURE,
        top_k=0, top_p=1.0, seed=SEED, topk_record=4,
        use_cache=True, capture_attention=False,
    )
    trace_uncached = speculative_decode(
        draft_model, target_model, tokenizer, prompt,
        max_new_tokens=MAX_NEW_TOKENS, gamma=GAMMA, temperature=TEMPERATURE,
        top_k=0, top_p=1.0, seed=SEED, topk_record=4,
        use_cache=False, capture_attention=False,
    )
    assert trace_cached.output_text == trace_uncached.output_text
    assert len(trace_cached.rounds) == len(trace_uncached.rounds)
    for rc, ru in zip(trace_cached.rounds, trace_uncached.rounds):
        assert len(rc.positions) == len(ru.positions)
        for pc, pu in zip(rc.positions, ru.positions):
            assert pc.q == pytest.approx(pu.q, abs=1e-5)
            assert pc.p == pytest.approx(pu.p, abs=1e-5)


def test_greedy_determinism_independent_of_seed(draft_model, target_model, tokenizer, prompt):
    t1 = speculative_decode(
        draft_model, target_model, tokenizer, prompt,
        max_new_tokens=10, gamma=GAMMA, temperature=0.0,
        top_k=0, top_p=1.0, seed=0, topk_record=4,
    )
    t2 = speculative_decode(
        draft_model, target_model, tokenizer, prompt,
        max_new_tokens=10, gamma=GAMMA, temperature=0.0,
        top_k=0, top_p=1.0, seed=999, topk_record=4,
    )
    assert t1.output_text == t2.output_text


def test_same_seed_gives_identical_output(draft_model, target_model, tokenizer, prompt):
    t1 = speculative_decode(
        draft_model, target_model, tokenizer, prompt,
        max_new_tokens=MAX_NEW_TOKENS, gamma=GAMMA, temperature=TEMPERATURE,
        top_k=0, top_p=1.0, seed=7, topk_record=4,
    )
    t2 = speculative_decode(
        draft_model, target_model, tokenizer, prompt,
        max_new_tokens=MAX_NEW_TOKENS, gamma=GAMMA, temperature=TEMPERATURE,
        top_k=0, top_p=1.0, seed=7, topk_record=4,
    )
    assert t1.output_text == t2.output_text


def test_different_seed_runs_without_error(draft_model, target_model, tokenizer, prompt):
    # Different seeds usually (not guaranteed) produce different output; we
    # only assert both runs succeed and are internally consistent.
    t1 = speculative_decode(
        draft_model, target_model, tokenizer, prompt,
        max_new_tokens=MAX_NEW_TOKENS, gamma=GAMMA, temperature=TEMPERATURE,
        top_k=0, top_p=1.0, seed=1, topk_record=4,
    )
    t2 = speculative_decode(
        draft_model, target_model, tokenizer, prompt,
        max_new_tokens=MAX_NEW_TOKENS, gamma=GAMMA, temperature=TEMPERATURE,
        top_k=0, top_p=1.0, seed=2, topk_record=4,
    )
    assert isinstance(t1.output_text, str)
    assert isinstance(t2.output_text, str)


def test_capture_attention_rows(draft_model, target_model, tokenizer, prompt):
    trace = speculative_decode(
        draft_model, target_model, tokenizer, prompt,
        max_new_tokens=MAX_NEW_TOKENS, gamma=GAMMA, temperature=TEMPERATURE,
        top_k=0, top_p=1.0, seed=SEED, topk_record=4,
        use_cache=True, capture_attention=True, attention_window=48,
    )
    saw_attention = False
    for r in trace.rounds:
        for p in r.positions:
            assert p.attention is not None, "attention capture enabled: every position should carry attention"
            saw_attention = True
            a = p.attention
            assert len(a.context_tokens) == len(a.draft_row) == len(a.target_row)
            draft_sum = sum(a.draft_row)
            target_sum = sum(a.target_row)
            assert draft_sum == pytest.approx(1.0, abs=0.05)
            assert target_sum == pytest.approx(1.0, abs=0.05)
    assert saw_attention


def test_autoregressive_decode_shape(target_model, tokenizer, prompt):
    result = autoregressive_decode(
        target_model, tokenizer, prompt, max_new_tokens=8,
        temperature=0.8, top_k=0, top_p=1.0, seed=0, use_cache=True,
    )
    assert isinstance(result, dict)
    assert result["tokens"] == 8
    assert isinstance(result["text"], str)
    assert result["wall_time_s"] >= 0
    assert result["tokens_per_s"] >= 0


def test_autoregressive_decode_deterministic_same_seed(target_model, tokenizer, prompt):
    r1 = autoregressive_decode(
        target_model, tokenizer, prompt, max_new_tokens=6, temperature=0.7, seed=3,
    )
    r2 = autoregressive_decode(
        target_model, tokenizer, prompt, max_new_tokens=6, temperature=0.7, seed=3,
    )
    assert r1["text"] == r2["text"]
