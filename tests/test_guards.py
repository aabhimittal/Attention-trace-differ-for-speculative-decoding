"""Edge cases the guards module exists to survive — no models needed."""
import math

import pytest
import torch

from specdec.core import warp_logits
from specdec.guards import (
    SpecDecodeError,
    StopCriteria,
    align_vocab,
    safe_probs,
    sanitize_logits,
    validate_sampling,
)


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------
@pytest.mark.parametrize("kwargs", [
    {"gamma": 0},
    {"gamma": -3},
    {"max_new_tokens": 0},
    {"top_k": -1},
    {"top_p": 0.0},
    {"top_p": -0.5},
    {"top_p": 1.5},
    {"temperature": float("nan")},
])
def test_invalid_sampling_configs_raise(kwargs):
    base = dict(temperature=0.8, top_k=0, top_p=1.0, gamma=4, max_new_tokens=8)
    base.update(kwargs)
    with pytest.raises(SpecDecodeError):
        validate_sampling(**base)


def test_valid_edge_configs_pass():
    validate_sampling(0.0, 0, 1.0, 1, 1)        # greedy, gamma=1, 1 token
    validate_sampling(1e-9, 1, 1e-6, 64, 4096)  # extreme but legal


# --------------------------------------------------------------------------
# numerical hardening
# --------------------------------------------------------------------------
def test_nan_logits_become_never_sampled():
    logits = torch.tensor([1.0, float("nan"), 3.0])
    out = sanitize_logits(logits)
    assert math.isinf(out[1]) and out[1] < 0
    probs = torch.softmax(out, dim=-1)
    assert probs[1] == 0.0
    assert torch.isfinite(probs).all()


def test_posinf_logits_are_clamped_to_largest_finite():
    logits = torch.tensor([1.0, float("inf"), 3.0])
    out = sanitize_logits(logits)
    assert float(out[1]) == 3.0


def test_strict_mode_raises_on_non_finite():
    with pytest.raises(SpecDecodeError):
        sanitize_logits(torch.tensor([1.0, float("nan")]), strict=True)


def test_all_nan_row_degrades_to_uniform_not_crash():
    probs = warp_logits(torch.full((5,), float("nan")), temperature=1.0)
    assert torch.isfinite(probs).all()
    assert pytest.approx(1.0, abs=1e-6) == float(probs.sum())


def test_safe_probs_recovers_from_all_zero_and_negative():
    for bad in (torch.zeros(4), torch.full((4,), -1.0),
                torch.tensor([float("nan")] * 4)):
        out = safe_probs(bad)
        assert pytest.approx(1.0, abs=1e-6) == float(out.sum())
        assert (out >= 0).all()


def test_warp_always_returns_a_valid_distribution():
    torch.manual_seed(0)
    logits = torch.randn(64)
    for t, k, p in [(1.0, 0, 1.0), (0.05, 1, 1.0), (2.0, 3, 0.01),
                    (1.0, 1000, 1.0), (1e-6, 0, 0.999)]:
        probs = warp_logits(logits, t, k, p)
        assert torch.isfinite(probs).all()
        assert pytest.approx(1.0, abs=1e-5) == float(probs.sum())
        assert (probs >= 0).all()


def test_greedy_warp_is_one_hot_at_the_argmax():
    logits = torch.tensor([0.1, 5.0, 0.3])
    probs = warp_logits(logits, temperature=0.0)
    assert int(probs.argmax()) == 1
    assert float(probs.sum()) == 1.0


# --------------------------------------------------------------------------
# vocabulary mismatch
# --------------------------------------------------------------------------
def test_align_vocab_truncates_and_renormalizes():
    probs = torch.tensor([0.4, 0.4, 0.1, 0.1])
    out = align_vocab(probs, 2)
    assert out.shape[-1] == 2
    assert pytest.approx(1.0, abs=1e-6) == float(out.sum())
    assert pytest.approx(0.5, abs=1e-6) == float(out[0])


def test_align_vocab_is_a_noop_when_not_wider():
    probs = torch.tensor([0.5, 0.5])
    assert align_vocab(probs, 2) is probs
    assert align_vocab(probs, None) is probs


def test_align_vocab_on_all_mass_above_the_cut_is_uniform_not_nan():
    probs = torch.tensor([0.0, 0.0, 1.0])
    out = align_vocab(probs, 2)
    assert torch.isfinite(out).all()
    assert pytest.approx(1.0, abs=1e-6) == float(out.sum())


# --------------------------------------------------------------------------
# stop criteria
# --------------------------------------------------------------------------
def test_no_criteria_is_inactive_and_never_cuts():
    s = StopCriteria()
    assert not s.active
    assert s.token_cut([1, 2, 3]) is None
    assert s.string_cut("anything") is None


def test_stop_token_cut_includes_or_excludes_the_token():
    inc = StopCriteria(stop_token_ids=[7])
    assert inc.token_cut([1, 7, 2]) == 2
    exc = StopCriteria(stop_token_ids=[7], include_stop_token=False)
    assert exc.token_cut([1, 7, 2]) == 1


def test_stop_token_first_in_the_round_yields_empty_completion():
    s = StopCriteria(stop_token_ids=[7], include_stop_token=False)
    assert s.token_cut([7, 1, 2]) == 0   # 0, not None — an empty but valid cut


def test_earliest_stop_string_wins():
    s = StopCriteria(stop_strings=["\n\n\n", "\n\n"])
    assert s.string_cut("ab\n\ncd") == 2


def test_empty_stop_strings_are_dropped():
    s = StopCriteria(stop_strings=["", None, "x"])
    assert s.stop_strings == ("x",)


def test_non_positive_deadline_rejected():
    with pytest.raises(SpecDecodeError):
        StopCriteria(max_time_s=0)


def test_from_tokenizer_picks_up_eos():
    class Tok:
        eos_token_id = 50256
    s = StopCriteria.from_tokenizer(Tok(), stop_token_ids=[3])
    assert set(s.stop_token_ids) == {3, 50256}
    assert s.active
