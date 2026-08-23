"""Adaptive gamma policies: speedup model, EMA controller, UCB bandit."""
import pytest

from specdec.policy import (
    BanditGamma,
    EMAGamma,
    FixedGamma,
    expected_speedup,
    expected_tokens_per_round,
    make_policy,
    optimal_gamma,
)


# --------------------------------------------------------------------------
# the speedup model
# --------------------------------------------------------------------------
def test_expected_tokens_matches_closed_form():
    # alpha=0.5, gamma=3 -> (1 - .5^4)/(1 - .5) = 1.875
    assert expected_tokens_per_round(0.5, 3) == pytest.approx(1.875)


def test_expected_tokens_edges():
    assert expected_tokens_per_round(0.0, 5) == pytest.approx(1.0)   # nothing sticks
    assert expected_tokens_per_round(1.0, 5) == pytest.approx(6.0)   # all + bonus
    assert expected_tokens_per_round(0.9, 0) == pytest.approx(1.0)   # gamma<1 guard


def test_expected_tokens_is_monotone_in_alpha_and_gamma():
    assert expected_tokens_per_round(0.3, 4) < expected_tokens_per_round(0.7, 4)
    assert expected_tokens_per_round(0.7, 2) < expected_tokens_per_round(0.7, 6)


def test_free_draft_makes_more_speculation_always_better():
    assert optimal_gamma(0.9, cost_ratio=0.0, max_gamma=8) == 8


def test_expensive_draft_collapses_gamma_to_one():
    assert optimal_gamma(0.2, cost_ratio=0.9, max_gamma=8) == 1


def test_optimal_gamma_grows_with_acceptance():
    c = 0.15
    gs = [optimal_gamma(a, c, 16) for a in (0.2, 0.5, 0.8, 0.95)]
    assert gs == sorted(gs)
    assert gs[0] < gs[-1]


def test_speedup_below_one_when_speculation_does_not_pay():
    assert expected_speedup(0.05, 8, 0.5) < 1.0


def test_negative_cost_ratio_is_clamped_not_dividing_by_zero():
    assert expected_speedup(0.5, 4, -3.0) > 0


# --------------------------------------------------------------------------
# fixed
# --------------------------------------------------------------------------
def test_fixed_never_moves():
    p = FixedGamma(5)
    for r in range(10):
        assert p.propose(r) == 5
        p.update(5, r % 6, 0.01, 0.02)
    assert p.state.rounds == 10


def test_fixed_rejects_zero_gamma():
    with pytest.raises(ValueError):
        FixedGamma(0)


# --------------------------------------------------------------------------
# EMA
# --------------------------------------------------------------------------
def test_ema_raises_gamma_when_everything_is_accepted():
    p = EMAGamma(gamma=2, decay=0.5, max_gamma=10, cost_ratio=0.05,
                 warmup_rounds=1)
    for _ in range(6):
        g = p.propose()
        p.update(g, g, 0.001, 0.02)
    assert p.propose() > 2


def test_ema_drops_gamma_when_nothing_is_accepted():
    p = EMAGamma(gamma=8, decay=0.5, min_gamma=1, cost_ratio=0.3,
                 warmup_rounds=1)
    for _ in range(8):
        g = p.propose()
        p.update(g, 0, 0.01, 0.02)
    assert p.propose() == 1


def test_ema_respects_its_bounds_under_extremes():
    p = EMAGamma(gamma=4, min_gamma=3, max_gamma=5, cost_ratio=0.0,
                 warmup_rounds=1)
    for accepted_all in (True, False):
        for _ in range(10):
            g = p.propose()
            p.update(g, g if accepted_all else 0, 0.001, 0.05)
            assert 3 <= p.propose() <= 5


def test_ema_holds_the_initial_gamma_during_warmup():
    p = EMAGamma(gamma=6, warmup_rounds=5, cost_ratio=0.5)
    p.update(6, 0, 0.01, 0.01)
    assert p.propose() == 6


def test_ema_infers_cost_ratio_from_timings_when_not_given():
    p = EMAGamma(gamma=4, warmup_rounds=1)
    p.update(4, 4, draft_time_s=0.004, target_time_s=0.100)
    # 0.001 s/draft token against a 0.1 s target call
    assert p.describe()["cost_ratio"] == pytest.approx(0.01, rel=1e-6)


def test_ema_rejects_bad_hyperparameters():
    with pytest.raises(ValueError):
        EMAGamma(decay=1.0)
    with pytest.raises(ValueError):
        EMAGamma(min_gamma=5, max_gamma=2)


def test_ema_zero_timings_do_not_blow_up():
    p = EMAGamma(gamma=3, warmup_rounds=1)
    p.update(3, 1, 0.0, 0.0)
    assert p.propose() >= 1
    assert p.describe()["cost_ratio"] == 0.0


# --------------------------------------------------------------------------
# bandit
# --------------------------------------------------------------------------
def test_bandit_explores_every_arm_before_exploiting():
    p = BanditGamma(candidates=[1, 2, 4])
    seen = []
    for _ in range(3):
        g = p.propose()
        seen.append(g)
        p.update(g, g, 0.001, 0.01)
    assert sorted(seen) == [1, 2, 4]
    assert all(a.pulls == 1 for a in p.arms.values())


def test_bandit_converges_on_the_fastest_arm():
    p = BanditGamma(candidates=[1, 8], exploration=0.2)
    for _ in range(40):
        g = p.propose()
        # gamma=8 emits far more tokens for the same wall time here
        p.update(g, g, draft_time_s=0.001 * g, target_time_s=0.05)
    assert p.arms[8].mean > p.arms[1].mean
    assert p.propose() == 8


def test_bandit_identical_rewards_do_not_produce_nan():
    p = BanditGamma(candidates=[2, 3])
    for _ in range(6):
        g = p.propose()
        p.update(g, 1, 0.0, 0.0)
    assert all(0.0 <= a.mean <= 1.0 for a in p.arms.values())


def test_bandit_deduplicates_and_sorts_candidates():
    p = BanditGamma(candidates=[4, 1, 4, 2])
    assert p.candidates == [1, 2, 4]


def test_bandit_rejects_invalid_candidates():
    with pytest.raises(ValueError):
        BanditGamma(candidates=[0, 2])


# --------------------------------------------------------------------------
# factory
# --------------------------------------------------------------------------
@pytest.mark.parametrize("name,cls", [
    ("fixed", FixedGamma), ("ema", EMAGamma), ("bandit", BanditGamma)])
def test_make_policy(name, cls):
    assert isinstance(make_policy(name), cls)


def test_make_policy_unknown_name_lists_the_valid_ones():
    with pytest.raises(ValueError, match="bandit"):
        make_policy("nope")
