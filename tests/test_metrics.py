"""Tests for specdec.metrics."""
import pytest
import torch

from specdec.metrics import attention_row_diff, distribution_diff


def _dist(*vals):
    t = torch.tensor(vals, dtype=torch.float32)
    return t / t.sum()


def test_distribution_diff_alpha_in_unit_interval():
    torch.manual_seed(0)
    p = torch.softmax(torch.randn(20), dim=-1)
    q = torch.softmax(torch.randn(20), dim=-1)
    dd = distribution_diff(p, q)
    assert 0.0 <= dd["alpha"] <= 1.0 + 1e-6


def test_distribution_diff_tv_equals_one_minus_alpha():
    torch.manual_seed(1)
    p = torch.softmax(torch.randn(15), dim=-1)
    q = torch.softmax(torch.randn(15), dim=-1)
    dd = distribution_diff(p, q)
    assert dd["tv"] == pytest.approx(1.0 - dd["alpha"], abs=1e-6)


def test_distribution_diff_identical_distributions():
    p = _dist(1.0, 2.0, 3.0, 4.0)
    q = p.clone()
    dd = distribution_diff(p, q)
    assert dd["alpha"] == pytest.approx(1.0, abs=1e-5)
    assert dd["tv"] == pytest.approx(0.0, abs=1e-5)
    assert dd["kl_qp"] == pytest.approx(0.0, abs=1e-4)
    assert dd["js"] == pytest.approx(0.0, abs=1e-4)


def test_distribution_diff_disjoint_supports():
    p = _dist(1.0, 1.0, 0.0, 0.0)
    q = _dist(0.0, 0.0, 1.0, 1.0)
    dd = distribution_diff(p, q)
    assert dd["alpha"] == pytest.approx(0.0, abs=1e-5)
    assert dd["tv"] == pytest.approx(1.0, abs=1e-5)
    # max divergence for disjoint supports
    assert dd["js"] == pytest.approx(0.6931471805599453, abs=1e-3)  # ln(2)


def test_distribution_diff_kl_qp_positive_when_different():
    p = _dist(4.0, 1.0, 1.0, 1.0)
    q = _dist(1.0, 1.0, 1.0, 4.0)
    dd = distribution_diff(p, q)
    assert dd["kl_qp"] > 0


def test_attention_row_diff_identical_rows():
    torch.manual_seed(2)
    a = torch.softmax(torch.randn(12), dim=-1)
    b = a.clone()
    ad = attention_row_diff(a, b)
    assert ad["l1"] == pytest.approx(0.0, abs=1e-5)
    assert ad["cosine"] == pytest.approx(1.0, abs=1e-5)
    assert ad["js"] == pytest.approx(0.0, abs=1e-4)


def test_attention_row_diff_different_rows():
    a = _dist(1.0, 0.0, 0.0, 0.0)
    b = _dist(0.0, 0.0, 0.0, 1.0)
    ad = attention_row_diff(a, b)
    assert ad["l1"] == pytest.approx(2.0, abs=1e-5)
    assert ad["cosine"] == pytest.approx(0.0, abs=1e-5)


def test_attention_row_diff_truncates_to_shorter_length():
    a = torch.tensor([0.5, 0.5, 0.0, 0.0])
    b = torch.tensor([0.5, 0.5])
    ad = attention_row_diff(a, b)
    assert ad["l1"] == pytest.approx(0.0, abs=1e-5)
    assert ad["cosine"] == pytest.approx(1.0, abs=1e-5)
